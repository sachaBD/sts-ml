"""Log-odds grid backup for trees with sampled chance outcomes."""

from dataclasses import dataclass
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


class _Fork:
    def __init__(self, axis, node, settings):
        gap = axis[:, None] - axis
        # A losing action integrates up to the winner, with a half cell at the tie.
        self.quadrature = np.tril(np.ones_like(gap), -1) + .5 * np.eye(len(axis))
        self.gap = np.maximum(0., gap)
        self.sd = settings.gap_sd
        logits = node.evaluation.logits if node.evaluation is not None else (0.,) * len(node.actions)
        self.centers = settings.logit_gap_scale * np.asarray(logits)

    def winners(self, child_weights):
        for winner, center in enumerate(self.centers):
            others = [i for i in range(len(self.centers)) if i != winner]
            kernels = [self.quadrature * np.exp(-.5 * ((self.gap - (center - self.centers[i])) / self.sd)**2)
                       for i in others]
            yield winner, others, kernels, [child_weights[i] @ kernel.T for i, kernel in zip(others, kernels)]

    def upward(self, child_weights):
        combined = np.zeros_like(child_weights[0])
        prior_mass = np.zeros(combined.shape[1])
        for winner, _, kernels, messages in self.winners(child_weights):
            combined += child_weights[winner] * np.prod(messages, axis=0)
            prior_mass += np.prod([kernel.sum(axis=1) for kernel in kernels], axis=0)
        if np.any(prior_mass <= 0):
            raise FloatingPointError('grid inference could not normalize the conditional gap prior')
        return combined / prior_mass, prior_mass

    def downward(self, outside, child_weights):
        result = [np.zeros_like(outside) for _ in child_weights]
        for winner, others, kernels, messages in self.winners(child_weights):
            # For each loser, integrate the winner and all *other* losers.
            prefix = [outside * child_weights[winner]]
            for message in messages:
                prefix.append(prefix[-1] * message)
            result[winner] += outside * np.prod(messages, axis=0)
            suffix = 1.
            for j in reversed(range(len(others))):
                result[others[j]] += (prefix[j] * suffix) @ kernels[j]
                suffix = suffix * messages[j]
        return result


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
    marginal = _rescale(weights).sum(axis=0)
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
                         bias_bins: int = 128, keep_distributions: bool = False) -> GridPosterior:
    """Noise and gaps in log-odds; action averages and summaries in probability."""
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
    center = readings[0]
    margin = 8 * hypot(settings.noise.shared_sd, settings.noise.node_sd)
    if sampled_children:
        margin = max(margin, WorldModel.tail_margin(settings.world_sd))
    radius = max(12., max(abs(reading - center) for reading in readings.values()) + margin)
    axis = center + ((np.arange(value_bins) + .5) / value_bins - .5) * (2 * radius)
    return _infer(tree, settings, readings, terminals, axis, (center - radius, center + radius), bias_bins,
                  keep_distributions)


def _infer(tree, settings, readings, terminals, axis, bounds, bias_bins, keep_distributions):
    values = _probability(axis)
    edges = [action for node in tree.nodes for action in node.actions]
    sampled = any(action.sampled for action in edges)
    noise = settings.noise
    drifts = noise.shared_sd > 0 and (sampled and noise.chance_correlation < 1 or any(
        not action.sampled for action in edges) and noise.deterministic_correlation < 1)
    bias, bias_weight = _bias_grid(list(readings.values()), noise, bias_bins, bounds, drifts)
    # Move messages between a successor's shared error and its state's.
    chance_drift = _drift_kernel(bias, noise.shared_sd, noise.chance_correlation)
    deterministic_drift = _drift_kernel(bias, noise.shared_sd, noise.deterministic_correlation)
    shape = (len(bias), len(axis))
    up, likelihoods, normalizers, worlds = {}, {}, {}, {}
    action_up = {}
    model = WorldModel(axis, settings.world_sd) if sampled else None
    for i in reversed(tree.order):
        if i in terminals:
            continue
        node = tree.nodes[i]
        likelihood = 1.
        if i in readings:
            residual = (readings[i] - axis - bias) / settings.noise.node_sd
            log_weight = -.5 * residual**2
            likelihood = np.exp(log_weight - log_weight.max())
        likelihoods[i] = likelihood
        messages = []
        for j, action in enumerate(node.actions):
            if action.sampled:
                backup = WorldBackup(model, action.children,
                                     {c: chance_drift @ up[c] for c in action.children if c not in terminals}, terminals)
                worlds[i, j] = backup
                messages.append(np.broadcast_to(backup.upward, shape))
            else:
                messages.append(deterministic_drift @ up[action.children[0]])
        action_up[i] = messages
        if len(messages) > 1:
            fork = _Fork(axis, node, settings)
            mass, normalizers[i] = fork.upward(messages)
        else:
            mass = messages[0] if messages else np.ones(shape)
        up[i] = _rescale(mass * likelihood)

    down = {0: np.broadcast_to(bias_weight, shape)}
    states, actions, action_world_sd = {}, {}, {}
    state_mass, action_mass = {}, {}
    for i in tree.order:
        if i in terminals:
            states[i] = Estimate(terminals[i], 0.)
            actions[i] = state_mass[i] = action_mass[i] = action_world_sd[i] = ()
            continue
        outside = down.pop(i)
        states[i], state_mass[i] = _summarize(values, outside * up[i], keep_distributions)
        node = tree.nodes[i]
        if not node.actions:
            actions[i] = action_mass[i] = action_world_sd[i] = ()
            continue
        context = _rescale(outside * likelihoods[i] / normalizers.get(i, 1.))
        messages = (context,)
        if len(node.actions) > 1:
            fork = _Fork(axis, node, settings)
            messages = fork.downward(context, action_up[i])
        actions[i], action_mass[i] = zip(*(_summarize(values, prior * likelihood, keep_distributions)
                                           for prior, likelihood in zip(messages, action_up[i])))
        action_world_sd[i] = tuple(worlds[i, j].spread_mean(message) if action.sampled else None
                                   for j, (action, message) in enumerate(zip(node.actions, messages)))
        for j, (action, message) in enumerate(zip(node.actions, messages)):
            if action.sampled:
                down.update((child, _rescale(chance_drift.T @ m)) for child, m in worlds[i, j].downward(message))
            else:
                down[action.children[0]] = _rescale(deterministic_drift.T @ message)
    ids = range(len(states))
    distributions = (GridDistributions(tuple(values.tolist()), tuple(state_mass[i] for i in ids),
                                       tuple(action_mass[i] for i in ids), tuple(axis.tolist()), terminals or None)
                     if keep_distributions else None)
    return GridPosterior(tuple(states[i] for i in ids), tuple(actions[i] for i in ids), distributions,
                         tuple(action_world_sd[i] for i in ids))
