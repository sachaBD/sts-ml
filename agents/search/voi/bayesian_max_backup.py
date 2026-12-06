"""Deterministic tree model and adaptive binary reference posterior."""

from dataclasses import dataclass, field
from math import hypot, isclose, isfinite, log, pi, sqrt

import numpy as np


@dataclass(frozen=True)
class Evaluation:
    value: float
    logits: tuple[float, ...] = ()
    value_logit: float | None = None
    exact_terminal: bool = False


@dataclass(frozen=True, init=False)
class ActionNode:
    outcomes: tuple[tuple[int, float], ...]  # (successor state ID, probability)

    def __init__(self, successor: int | None = None, *, outcomes: tuple[tuple[int, float], ...] | None = None):
        if (successor is None) == (outcomes is None):
            raise ValueError('specify either one successor or weighted outcomes')
        weights = {}
        for child, weight in ((successor, 1.),) if outcomes is None else outcomes:
            if not isinstance(child, int) or not isfinite(weight) or weight <= 0:
                raise ValueError('expected integer outcome IDs and positive finite probabilities')
            weights[child] = weights.get(child, 0.) + weight
        total = sum(weights.values())
        if not isclose(total, 1.):
            raise ValueError('outcome probabilities must sum to one')
        object.__setattr__(self, 'outcomes', tuple((child, weight / total) for child, weight in weights.items()))


@dataclass(frozen=True, init=False)
class Node:
    actions: tuple[ActionNode, ...]
    evaluation: Evaluation | None

    def __init__(self, children: tuple[int, ...] = (), evaluation: Evaluation | None = None,
                 *, actions: tuple[ActionNode, ...] | None = None):
        if actions is not None and children:
            raise ValueError('specify actions or successor IDs, not both')
        object.__setattr__(self, 'actions', tuple(ActionNode(i) for i in children) if actions is None else tuple(actions))
        object.__setattr__(self, 'evaluation', evaluation)

    @property
    def children(self) -> tuple[int, ...]:
        return tuple(child for action in self.actions for child, _ in action.outcomes)


@dataclass(frozen=True)
class Tree:
    nodes: tuple[Node, ...]  # Indexed state nodes; their actions are stored in logit order.
    order: tuple[int, ...] = field(init=False, repr=False)
    leaves: tuple[int, ...] = field(init=False)

    def __post_init__(self):
        if not self.nodes:
            raise ValueError('expected a root at node 0')
        order = [0]
        seen = {0}
        for node_id in order:
            node = self.nodes[node_id]
            if node.evaluation is not None:
                value, logits = node.evaluation.value, node.evaluation.logits
                if len(logits) != len(node.actions) or not all(map(isfinite, (value, *logits))):
                    raise ValueError('expected a finite value and one finite logit per action')
                reading = node.evaluation.value_logit
                if reading is not None and not isfinite(reading):
                    raise ValueError('expected a finite value logit')
                if node.evaluation.exact_terminal and (node.actions or value not in (0., 1.) or reading is not None):
                    raise ValueError('an exact terminal must be a win or loss with no actions or value logit')
            for child in node.children:
                if not 0 <= child < len(self.nodes) or child in seen:
                    raise ValueError('expected a tree without cycles or shared children')
                if node.evaluation is None and self.nodes[child].evaluation is not None:
                    raise ValueError('evaluated node below an unevaluated node')
                seen.add(child)
                order.append(child)
        if len(order) != len(self.nodes):
            raise ValueError('unreachable nodes')
        object.__setattr__(self, 'order', tuple(order))
        object.__setattr__(self, 'leaves', tuple(i for i, node in enumerate(self.nodes) if not node.children))


@dataclass(frozen=True)
class Noise:
    shared_sd: float
    node_sd: float

    def __post_init__(self):
        if not isfinite(self.shared_sd) or not isfinite(self.node_sd) or self.shared_sd < 0 or self.node_sd <= 0:
            raise ValueError('invalid noise scales')


@dataclass(frozen=True)
class Settings:
    noise: Noise
    logit_gap_scale: float = .10
    gap_sd: float = .20
    tolerance: float = 5e-4
    max_subdivisions: int = 10_000

    def __post_init__(self):
        if (not all(map(isfinite, (self.logit_gap_scale, self.gap_sd, self.tolerance)))
                or self.logit_gap_scale < 0 or self.gap_sd <= 0 or self.tolerance <= 0 or self.max_subdivisions < 0):
            raise ValueError('invalid inference settings')


@dataclass(frozen=True)
class Estimate:
    mean: float
    sd: float


@dataclass(frozen=True)
class InferenceResult:
    estimates: tuple[Estimate, ...] | None
    status: str
    subdivisions: int


def backup_values(tree: Tree, leaf_values):
    """The last axis of leaf_values is in tree.leaves order; output is in node ID order."""
    leaves = np.asarray(leaf_values, dtype=float)
    if not leaves.ndim or leaves.shape[-1] != len(tree.leaves) or not np.all((leaves >= 0) & (leaves <= 1)):
        raise ValueError('expected one win probability per leaf')
    values = np.empty((*leaves.shape[:-1], len(tree.nodes)))
    values[..., list(tree.leaves)] = leaves
    for node_id in reversed(tree.order):
        actions = tree.nodes[node_id].actions
        if actions:
            means = [sum(weight * values[..., child] for child, weight in action.outcomes) for action in actions]
            values[..., node_id] = np.maximum.reduce(means)
    return values


def log_likelihood(tree: Tree, leaf_values, noise: Noise):
    """Log likelihood of the observed values with the shared Gaussian offset integrated out."""
    if any(node.evaluation and node.evaluation.exact_terminal for node in tree.nodes):
        raise ValueError('the probability-space likelihood does not support exact terminals')
    values = backup_values(tree, leaf_values)
    observed = [(i, node.evaluation.value) for i, node in enumerate(tree.nodes) if node.evaluation is not None]
    if not observed:
        return np.zeros(values.shape[:-1])
    indices, outputs = zip(*observed)
    residuals = np.asarray(outputs) - values[..., list(indices)]
    count = len(indices)
    mean = residuals.mean(axis=-1)
    centered = (residuals - mean[..., None]) / noise.node_sd
    # Shared noise affects the residual vector only along the all-ones direction.
    common_sd = hypot(noise.node_sd, sqrt(count) * noise.shared_sd)
    common = mean / common_sd * sqrt(count)
    return (-.5 * count * log(2 * pi) - (count - 1) * log(noise.node_sd) - log(common_sd)
            - .5 * (np.sum(centered**2, axis=-1) + common**2))


class _NumericalFailure(Exception):
    pass


def _gap_kernel(gap, center, sd):
    # At fixed max, the uniform-average density contributes the inverse interval width.
    return -.5 * ((gap - center) / sd)**2 - np.log1p(-np.abs(gap))


def _conditional_gap_weight(gap, parent, center, sd, tolerance):
    from scipy.integrate import quad_vec

    shift = -.5 * ((np.clip(center, -parent, parent) - center) / sd)**2

    def density(u):
        d = u * parent
        return np.exp(_gap_kernel(d, center, sd) - shift) + np.exp(_gap_kernel(-d, center, sd) - shift)

    mass, error, info = quad_vec(density, 0, 1, epsabs=0, epsrel=tolerance, norm='max', full_output=True)
    if not info.success or not np.all(np.isfinite(mass) & (mass > 0)) or error > tolerance * mass.min():
        raise _NumericalFailure
    # The factor of two converts the signed gap integral to a unit-interval integral.
    return log(2) + _gap_kernel(gap, center, sd) - shift - np.log(mass)


def _prior_coordinates(tree, points, settings):
    values = np.empty((len(points), len(tree.nodes)))
    weights = np.zeros(len(points))
    gap_axes = iter(points.T[1:])
    first_gap = 2 * next(gap_axes) - 1 if points.shape[1] > 1 else np.zeros(len(points))
    # At the first fork use (average, gap); the uniform average cancels its Jacobian.
    values[:, 0] = abs(first_gap) + points[:, 0] * (1 - abs(first_gap))
    first_fork = True
    for node_id in tree.order:
        node = tree.nodes[node_id]
        if not node.children:
            continue
        parent = values[:, node_id]
        if len(node.children) == 1:
            values[:, node.children[0]] = parent
            continue
        center = 0.
        if node.evaluation is not None and settings.logit_gap_scale:
            left, right = node.evaluation.logits
            center = settings.logit_gap_scale * (left - right)
        if first_fork:
            gap = first_gap
            weights -= .5 * ((gap - center) / settings.gap_sd)**2
            first_fork = False
        else:
            gap = (2 * next(gap_axes) - 1) * parent
            weights += _conditional_gap_weight(gap, parent, center, settings.gap_sd, min(1e-8, settings.tolerance / 100))
        left, right = node.children
        values[:, left] = parent + np.minimum(0., gap)
        values[:, right] = parent - np.maximum(0., gap)
    return values[:, list(tree.leaves)], weights


def infer(tree: Tree, settings: Settings) -> InferenceResult:
    """Estimate every node under one joint posterior, or report non-convergence."""
    if any(len(action.outcomes) > 1 for node in tree.nodes for action in node.actions):
        raise ValueError('chance actions require grid inference')
    if any(len(node.children) > 2 for node in tree.nodes):
        raise ValueError('adaptive inference expects at most two children per node')
    dimensions = len(tree.leaves)
    # The multivariate rule has 2**dimensions corner points even before subdivision.
    if dimensions > 16:
        return InferenceResult(None, 'dimension_limit', 0)
    side = np.ones(dimensions)

    def integrand(points):
        leaves, log_prior = _prior_coordinates(tree, points, settings)
        values = backup_values(tree, leaves)
        weights = np.exp(log_likelihood(tree, leaves, settings.noise) + log_prior)
        if not np.all(np.isfinite(weights)):
            raise _NumericalFailure
        return weights[:, None] * np.column_stack((np.ones(len(points)), values, values**2))

    from scipy.integrate import cubature

    try:
        result = cubature(integrand, np.zeros(dimensions), side, rule='gk21' if dimensions == 1 else 'genz-malik',
                          rtol=settings.tolerance / 20, max_subdivisions=settings.max_subdivisions)
    except _NumericalFailure:
        return InferenceResult(None, 'numerical_failure', 0)
    if result.status != 'converged':
        return InferenceResult(None, result.status, result.subdivisions)

    mass, *moments = result.estimate
    error, *moment_errors = result.error
    if not mass > error:
        return InferenceResult(None, 'numerical_failure', result.subdivisions)
    moments = np.array(moments)
    moment_errors = np.array(moment_errors)
    means, seconds = np.split(moments / mass, 2)
    sds = np.sqrt(np.maximum(0, seconds - means**2))
    ml, sl = np.split(np.maximum(0, (moments - moment_errors) / (mass + error)), 2)
    mh, sh = np.split(np.minimum(1, (moments + moment_errors) / (mass - error)), 2)
    sd_low = np.sqrt(np.maximum(0, sl - mh**2))
    sd_high = np.sqrt(np.maximum(0, sh - ml**2))
    if np.max([means - ml, mh - means, sds - sd_low, sd_high - sds]) > settings.tolerance:
        return InferenceResult(None, 'tolerance_not_met', result.subdivisions)
    return InferenceResult(tuple(Estimate(float(m), float(s)) for m, s in zip(means, sds)),
                           'converged', result.subdivisions)
