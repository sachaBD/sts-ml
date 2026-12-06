"""Log-odds grid backup for trees with sampled chance outcomes."""

from dataclasses import dataclass
from functools import cache, reduce
from math import hypot, log, log1p, sqrt

import numpy as np

from .bayesian_max_backup import Estimate, Settings, Tree
from .bayesian_world_backup import WorldBackup, WorldModel


def _probability(log_odds):
    return np.exp(-np.logaddexp(0., -log_odds))


def _rescale(weights):
    peak = weights.max()
    if not np.isfinite(peak) or peak <= 0:
        raise FloatingPointError('grid inference lost all mass')
    return weights / peak


def _bias_grid(observed, noise, bins, bounds, drift):
    if not noise.shared_sd:
        return np.zeros((1, 1)), np.ones((1, 1))
    # For any fixed assignment of true values, b's conditional mean is in
    # this interval and its conditional SD is constant. Cover all such Gaussians.
    mean = np.mean(observed)
    error_sd = noise.node_sd / sqrt(len(observed))
    total_sd = hypot(error_sd, noise.shared_sd)
    shrinkage = (noise.shared_sd / total_sd)**2
    margin = 8 * (noise.shared_sd / total_sd) * error_sd
    lo, hi = bounds
    lower, upper = shrinkage * (mean - hi) - margin, shrinkage * (mean - lo) + margin
    if drift:
        # A drifted error sees only part of the readings, so also cover its prior.
        lower, upper = min(lower, -8 * noise.shared_sd), max(upper, 8 * noise.shared_sd)
    bias = (lower + (np.arange(bins) + .5) * ((upper - lower) / bins))[:, None]
    log_weight = -.5 * (bias / noise.shared_sd)**2
    return bias, np.exp(log_weight - log_weight.max())


def _drift_kernel(bias, shared_sd, rho):
    """Row i: a successor's shared error given its state's error is bias[i]."""
    if rho == 1 or not shared_sd:
        return np.eye(len(bias))
    b = bias.ravel()
    log_kernel = -.5 * ((b - rho * b[:, None]) / (shared_sd * sqrt(1 - rho**2)))**2
    kernel = np.exp(log_kernel - log_kernel.max(axis=1, keepdims=True))
    return kernel / kernel.sum(axis=1, keepdims=True)


def _fork_logits(node):
    return node.evaluation.logits if node.evaluation is not None else (0.,) * len(node.actions)


@cache
def _lag(size):
    """Row minus column; above the diagonal, `size`."""
    lag = np.subtract.outer(np.arange(size), np.arange(size))
    lag = np.where(lag >= 0, lag, size)
    lag.flags.writeable = False
    return lag


class _Fork:
    def __init__(self, axis, logits, settings):
        # On evenly spaced bins a gap kernel depends only on the lag between bins.
        self.lag = _lag(len(axis))
        self.gaps = np.arange(len(axis)) * (axis[1] - axis[0])
        self.sd = settings.gap_sd
        self.centers = settings.logit_gap_scale * np.asarray(logits)

    def kernel(self, offset):
        weights = np.exp(-.5 * ((self.gaps - offset) / self.sd)**2)
        # A losing action integrates up to the winner, with a half cell at the tie.
        weights[0] *= .5
        return np.append(weights, 0.)[self.lag]

    def winners(self, child_weights):
        for winner, center in enumerate(self.centers):
            others = [i for i in range(len(self.centers)) if i != winner]
            kernels = [self.kernel(center - self.centers[i]) for i in others]
            yield winner, others, kernels, [child_weights[i] @ kernel.T for i, kernel in zip(others, kernels)]

    def upward(self, child_weights):
        combined = np.zeros(np.broadcast_shapes(*(w.shape for w in child_weights)))
        prior_mass = np.zeros(combined.shape[-1])
        for winner, _, kernels, messages in self.winners(child_weights):
            combined += child_weights[winner] * reduce(np.multiply, messages)
            prior_mass += np.prod([kernel.sum(axis=1) for kernel in kernels], axis=0)
        if np.any(prior_mass <= 0):
            raise FloatingPointError('grid inference could not normalize the conditional gap prior')
        return combined / prior_mass, prior_mass

    def downward(self, outside, child_weights):
        shape = np.broadcast_shapes(outside.shape, *(w.shape for w in child_weights))
        result = [np.zeros(shape) for _ in child_weights]
        for winner, others, kernels, messages in self.winners(child_weights):
            # For each loser, integrate the winner and all *other* losers.
            prefix = [outside * child_weights[winner]]
            for message in messages:
                prefix.append(prefix[-1] * message)
            result[winner] += outside * reduce(np.multiply, messages)
            suffix = 1.
            for j in reversed(range(len(others))):
                result[others[j]] += (prefix[j] * suffix) @ kernels[j]
                suffix = suffix * messages[j]
        return result


@dataclass(frozen=True, eq=False)
class Grid:
    log_odds: np.ndarray  # value bin centers, evenly spaced
    bias: np.ndarray  # shared error bin centers, as a column
    bias_weight: np.ndarray  # the shared error's prior at those centers, as a column


@dataclass(frozen=True)
class GridDistributions:
    values: tuple[float, ...]
    states: tuple[tuple[float, ...], ...]
    actions: tuple[tuple[tuple[float, ...], ...], ...]
    log_odds: tuple[float, ...] | None = None
    exact_states: dict[int, float] | None = None

    def state_median(self, node_id: int) -> float:
        if self.exact_states and node_id in self.exact_states:
            return self.exact_states[node_id]
        mass = np.asarray(self.states[node_id])
        cdf_at_centers = np.cumsum(mass) - .5 * mass
        if self.log_odds is not None:
            return float(_probability(np.interp(.5, cdf_at_centers, self.log_odds)))
        return float(np.interp(.5, cdf_at_centers, self.values))


@dataclass(frozen=True)
class GridPosterior:
    states: tuple[Estimate, ...]
    actions: tuple[tuple[Estimate, ...], ...]
    distributions: GridDistributions | None = None
    action_world_sd: tuple[tuple[float | None, ...], ...] = ()


def _summarize(values, weights, keep_distributions):
    marginal = _rescale(weights).reshape(-1, weights.shape[-1]).sum(axis=0)
    marginal /= marginal.sum()
    mean = float(marginal @ values)
    estimate = Estimate(mean, sqrt(marginal @ (values - mean)**2))
    return estimate, tuple(marginal.tolist()) if keep_distributions else ()


def infer_grid(tree: Tree, settings: Settings, *, value_bins: int = 257,
               bias_bins: int = 128) -> tuple[Estimate, ...]:
    """Return state moments in node ID order."""
    return infer_grid_posterior(tree, settings, value_bins=value_bins, bias_bins=bias_bins).states


def _log_odds_reading(evaluation):
    if not 0 <= evaluation.value <= 1:
        raise ValueError('expected an NN value in [0, 1]')
    if evaluation.value_logit is not None:
        return evaluation.value_logit
    if evaluation.value in (0., 1.):
        # Without the raw logit, an endpoint is only a finite, high-confidence reading.
        return log(99.) if evaluation.value else -log(99.)
    return log(evaluation.value) - log1p(-evaluation.value)


def infer_grid_posterior(tree: Tree, settings: Settings, *, value_bins: int = 257,
                         bias_bins: int = 128, keep_distributions: bool = False,
                         grid: Grid | None = None) -> GridPosterior:
    """Noise and gaps in log-odds; action averages and summaries in probability.

    Without a grid, the grid covers the tree's readings with value_bins by bias_bins cells.
    """
    if value_bins < 2 or bias_bins < 2:
        raise ValueError('expected at least two bins per grid axis')
    if tree.nodes[0].evaluation is None:
        raise ValueError('log-odds inference requires a root evaluation')
    exact = {i: node.evaluation.value for i, node in enumerate(tree.nodes)
             if node.evaluation and node.evaluation.exact_terminal}
    sampled_children = {child for node in tree.nodes for action in node.actions if action.sampled
                        for child in action.children}
    terminals = {i: value for i, value in exact.items() if i in sampled_children}
    if exact.keys() - terminals.keys():
        if any(action.sampled for node in tree.nodes for action in node.actions) or any(
                len(node.children) > 1 for node in tree.nodes):
            raise ValueError('exact terminals require a sampled action or a forced chain')
        value, = exact.values()
        states = (Estimate(value, 0.),) * len(tree.nodes)
        actions = tuple((states[0],) if node.actions else () for node in tree.nodes)
        distributions = GridDistributions((value,), ((1.,),) * len(states),
                                          tuple(((1.,),) if row else () for row in actions))
        return GridPosterior(states, actions, distributions if keep_distributions else None,
                             tuple((None,) * len(row) for row in actions))
    readings = {i: _log_odds_reading(node.evaluation) for i, node in enumerate(tree.nodes)
                if node.evaluation is not None and i not in terminals}
    if grid is not None:
        return _infer(tree, settings, readings, terminals, grid, keep_distributions)
    center = readings[0]
    margin = 8 * hypot(settings.noise.shared_sd, settings.noise.node_sd)
    if sampled_children:
        margin = max(margin, WorldModel.tail_margin(settings.world_sd))
    radius = max(12., max(abs(reading - center) for reading in readings.values()) + margin)
    axis = center + ((np.arange(value_bins) + .5) / value_bins - .5) * (2 * radius)
    noise = settings.noise
    edges = [action for node in tree.nodes for action in node.actions]
    drifts = noise.shared_sd > 0 and (sampled_children and noise.chance_correlation < 1 or any(
        not action.sampled for action in edges) and noise.deterministic_correlation < 1)
    bias, bias_weight = _bias_grid(list(readings.values()), noise, bias_bins, (center - radius, center + radius),
                                   drifts)
    return _infer(tree, settings, readings, terminals, Grid(axis, bias, bias_weight), keep_distributions)


# Exact inference with shared states conditions on each shared state's value.
# A message's leading axes are those values, one per label (the shared state's ID),
# followed by the shared error and the value axes.
MAX_MESSAGE_CELLS = 1 << 25


@dataclass(frozen=True)
class _Message:
    weights: np.ndarray
    labels: tuple[int, ...] = ()

    def aligned(self, labels):
        """Weights with leading axes for `labels`; any label not in this message must be in `labels`."""
        if labels == self.labels:
            return self.weights
        missing = tuple(label for label in labels if label not in self.labels)
        weights = self.weights.reshape(self.weights.shape[:len(self.labels)] + (1,) * len(missing)
                                       + self.weights.shape[len(self.labels):])
        current = self.labels + missing
        return weights.transpose([current.index(label) for label in labels] + [len(labels), len(labels) + 1])

    def summed(self, labels):
        """Marginalize the values of shared states outside `labels`, then align to `labels`."""
        gone = tuple(axis for axis, label in enumerate(self.labels) if label not in labels)
        kept = tuple(label for label in self.labels if label in labels)
        return _Message(_Message(self.weights.sum(axis=gone) if gone else self.weights, kept).aligned(labels), labels)

    def through(self, kernel):
        """Apply a kernel to the shared error axis."""
        return _Message(kernel @ self.weights, self.labels)

    def condition(self, label):
        """Tie this state's value to a new leading axis: a shared state's message to its first parent."""
        size = self.weights.shape[-1]
        _check_size(self.weights.size * size)
        return _Message(self.weights[..., None, :, :] * np.eye(size)[:, None, :], self.labels + (label,))

    def collapse(self, label):
        """Read a conditioned shared state's own value from its leading axis."""
        weights = np.moveaxis(self.weights, self.labels.index(label), -3)
        return _Message(np.einsum('...ibi->...bi', weights), tuple(x for x in self.labels if x != label))


def _check_size(cells):
    if cells > MAX_MESSAGE_CELLS:
        raise ValueError(f'exact inference over these transpositions needs {cells:,} grid cells per message; '
                         'use fewer bins or fewer overlapping transpositions')


def _union(messages):
    return tuple(sorted({label for message in messages for label in message.labels}))


def _product(messages):
    labels = _union(messages)
    weights = reduce(np.multiply, (m.aligned(labels) for m in messages))
    _check_size(weights.size)
    return _Message(weights, labels)


def _dominators(tree):
    """Closest dominator of each state: the nearest ancestor on every path from the root."""
    parents = {i: set() for i in tree.order}
    for i in tree.order:
        for child in tree.nodes[i].children:
            parents[child].add(i)
    dominators = {0: {0}}
    for i in tree.order[1:]:
        dominators[i] = {i} | set.intersection(*(dominators[p] for p in parents[i]))
    return {i: max(dominators[i] - {i}, key=lambda d: len(dominators[d])) for i in tree.order[1:]}


def _infer(tree, settings, readings, terminals, grid, keep_distributions):
    axis, bias, bias_weight = grid.log_odds, grid.bias, grid.bias_weight
    values = _probability(axis)
    sampled = any(action.sampled for node in tree.nodes for action in node.actions)
    noise = settings.noise
    # Move messages between a successor's shared error and its state's.
    chance_drift = _drift_kernel(bias, noise.shared_sd, noise.chance_correlation)
    deterministic_drift = _drift_kernel(bias, noise.shared_sd, noise.deterministic_correlation)
    shape = (len(bias), len(axis))
    model = WorldModel(axis, settings.world_sd) if sampled else None

    # A state reached by several actions is a transposition. Its evidence and shared error
    # belong to the first action that reaches it; every other action only ties its value
    # to that state's. Each shared value is summed out at the state's closest dominator.
    incoming = {}
    for i in tree.order:
        for j, action in enumerate(tree.nodes[i].actions):
            for child in action.children:
                if child not in terminals:
                    incoming.setdefault(child, []).append((i, j))
    first = {child: sources[0] for child, sources in incoming.items() if len(sources) > 1}
    closes = {}
    for state, dominator in _dominators(tree).items():
        if state in first:
            closes.setdefault(dominator, []).append(state)
    tie = {state: _Message(np.eye(len(axis))[:, None, :], (state,)) for state in first}
    up, likelihoods, normalizers, worlds, action_up = {}, {}, {}, {}, {}

    def outcome(i, j, child, drift):
        if child in first and first[child] != (i, j):
            return tie[child]
        message = up[child].through(drift)
        return message.condition(child) if child in first else message

    for i in reversed(tree.order):
        if i in terminals:
            continue
        node = tree.nodes[i]
        likelihood = np.ones((1, 1))
        if i in readings:
            residual = (readings[i] - axis - bias) / settings.noise.node_sd
            log_weight = -.5 * residual**2
            likelihood = np.exp(log_weight - log_weight.max())
        likelihoods[i] = likelihood
        messages = []
        for j, action in enumerate(node.actions):
            if action.sampled:
                outcomes = {c: outcome(i, j, c, chance_drift) for c in action.children if c not in terminals}
                labels = _union(outcomes.values())
                backup = WorldBackup(model, action.children, {c: m.aligned(labels) for c, m in outcomes.items()},
                                     terminals)
                worlds[i, j] = backup
                messages.append(_Message(backup.upward, labels))
            else:
                messages.append(outcome(i, j, action.children[0], deterministic_drift))
        action_up[i] = messages
        if len(messages) > 1:
            labels = _union(messages)
            fork = _Fork(axis, _fork_logits(node), settings)
            mass, normalizers[i] = fork.upward([m.aligned(labels) for m in messages])
            mass = _Message(mass, labels)
        else:
            mass = messages[0] if messages else _Message(np.ones(shape))
        mass = _product((mass, _Message(likelihood))).summed(
            tuple(label for label in mass.labels if label not in closes.get(i, ())))
        up[i] = _Message(_rescale(mass.weights), mass.labels)

    down = {0: _Message(np.broadcast_to(bias_weight, shape))}
    states, actions, action_world_sd = {}, {}, {}
    state_mass, action_mass = {}, {}
    for i in tree.order:
        if i in terminals:
            states[i] = Estimate(terminals[i], 0.)
            actions[i] = state_mass[i] = action_mass[i] = action_world_sd[i] = ()
            continue
        outside = down.pop(i)
        states[i], state_mass[i] = _summarize(values, _product((outside, up[i])).weights, keep_distributions)
        node = tree.nodes[i]
        if not node.actions:
            actions[i] = action_mass[i] = action_world_sd[i] = ()
            continue
        context = _product((outside, _Message(likelihoods[i] / normalizers.get(i, 1.))))
        if len(node.actions) > 1:
            labels = _union((context, *action_up[i]))
            priors = _Fork(axis, _fork_logits(node), settings).downward(context.aligned(labels),
                                                          [m.aligned(labels) for m in action_up[i]])
            priors = [_Message(prior, labels).summed(m.labels) for prior, m in zip(priors, action_up[i])]
        else:
            priors = [context.summed(action_up[i][0].labels)]
        actions[i], action_mass[i] = zip(*(_summarize(values, _product((prior, likelihood)).weights,
                                                      keep_distributions)
                                           for prior, likelihood in zip(priors, action_up[i])))
        action_world_sd[i] = tuple(worlds[i, j].spread_mean(prior.weights) if action.sampled else None
                                   for j, (action, prior) in enumerate(zip(node.actions, priors)))
        for j, (action, prior) in enumerate(zip(node.actions, priors)):
            if action.sampled:
                children = ((c, _Message(m, prior.labels), chance_drift) for c, m in worlds[i, j].downward(prior.weights))
            else:
                children = ((action.children[0], prior, deterministic_drift),)
            for child, message, drift in children:
                if child in first and first[child] != (i, j):
                    continue
                if child in first:
                    message = message.summed(tuple(sorted({*up[child].labels, child}))).collapse(child)
                message = message.through(drift.T).summed(up[child].labels)
                down[child] = _Message(_rescale(message.weights), message.labels)
    ids = range(len(states))
    distributions = (GridDistributions(tuple(values.tolist()), tuple(state_mass[i] for i in ids),
                                       tuple(action_mass[i] for i in ids), tuple(axis.tolist()), terminals or None)
                     if keep_distributions else None)
    return GridPosterior(tuple(states[i] for i in ids), tuple(actions[i] for i in ids), distributions,
                         tuple(action_world_sd[i] for i in ids))
