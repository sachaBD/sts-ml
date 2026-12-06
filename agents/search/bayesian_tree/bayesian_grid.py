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
    if not noise.shared_sd or not observed:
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
    def __init__(self, axis, logits, settings):
        gap = axis[:, None] - axis
        # A losing action integrates up to the winner, with a half cell at the tie.
        self.quadrature = np.tril(np.ones_like(gap), -1) + .5 * np.eye(len(axis))
        self.gap = np.maximum(0., gap)
        self.sd = settings.gap_sd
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

    def state_median(self, node_id: int) -> float | None:
        if self.exact_states and node_id in self.exact_states:
            return self.exact_states[node_id]
        if not self.states[node_id]:
            return None
        mass = np.asarray(self.states[node_id])
        cdf_at_centers = np.cumsum(mass) - .5 * mass
        if self.log_odds is not None:
            return float(_probability(np.interp(.5, cdf_at_centers, self.log_odds)))
        return float(np.interp(.5, cdf_at_centers, self.values))


@dataclass(frozen=True)
class GridPosterior:
    states: tuple[Estimate | None, ...]
    actions: tuple[tuple[Estimate | None, ...], ...]
    distributions: GridDistributions | None = None
    action_world_sd: tuple[tuple[float | None, ...], ...] = ()


def _summarize(values, weights, keep_distributions):
    marginal = _rescale(weights).sum(axis=0)
    marginal /= marginal.sum()
    mean = float(marginal @ values)
    estimate = Estimate(mean, sqrt(marginal @ (values - mean)**2))
    return estimate, tuple(marginal.tolist()) if keep_distributions else ()


def infer_grid(tree: Tree, settings: Settings, *, value_bins: int = 257,
               bias_bins: int = 128) -> tuple[Estimate | None, ...]:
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


def _propagate_exact(tree):
    states, actions = {}, {}
    for i in reversed(tree.order):
        node = tree.nodes[i]
        if node.evaluation and node.evaluation.exact_terminal:
            states[i] = node.evaluation.value
            continue
        if not node.actions:
            continue
        for j, action in enumerate(node.actions):
            if not action.sampled and action.children[0] in states:
                actions[i, j] = states[action.children[0]]
        if any(actions.get((i, j)) == 1. for j in range(len(node.actions))):
            states[i] = 1.
        elif all(actions.get((i, j)) == 0. for j in range(len(node.actions))):
            states[i] = 0.
    return states, actions


def _has_proper_evidence(tree, exact_states, action):
    if not action.sampled:
        child = action.children[0]
        return child not in exact_states and tree.nodes[child].evaluation is not None
    wins = any(exact_states.get(child) == 1. for child in action.children)
    losses = any(exact_states.get(child) == 0. for child in action.children)
    observed = any(child not in exact_states and tree.nodes[child].evaluation is not None for child in action.children)
    return observed or (wins and losses)


def _active_logits(node, active):
    if node.evaluation is None:
        return (0.,) * len(active)
    return tuple(node.evaluation.logits[j] for j in active)


def infer_grid_posterior(tree: Tree, settings: Settings, *, value_bins: int = 257,
                         bias_bins: int = 128, keep_distributions: bool = False) -> GridPosterior:
    """Noise and gaps in log-odds; action averages and summaries in probability."""
    if value_bins < 2 or bias_bins < 2:
        raise ValueError('expected at least two bins per grid axis')
    if tree.nodes[0].evaluation is None:
        raise ValueError('log-odds inference requires a root evaluation')
    exact_states, exact_actions = _propagate_exact(tree)
    readings = {i: _log_odds_reading(node.evaluation) for i, node in enumerate(tree.nodes)
                if node.evaluation is not None and i not in exact_states}
    has_proper_sibling = any(
        i in exact_states and (i, j) not in exact_actions and _has_proper_evidence(tree, exact_states, action)
        for i, node in enumerate(tree.nodes) for j, action in enumerate(node.actions)
    )
    if not readings and not has_proper_sibling:
        states = tuple(Estimate(exact_states[i], 0.) if i in exact_states else None for i in range(len(tree.nodes)))
        actions = tuple(
            tuple(Estimate(exact_actions[i, j], 0.) if (i, j) in exact_actions else None for j in range(len(node.actions)))
            for i, node in enumerate(tree.nodes)
        )
        distributions = GridDistributions((), ((),) * len(states), tuple(((),) * len(row) for row in actions),
                                          exact_states=exact_states or None)
        return GridPosterior(states, actions, distributions if keep_distributions else None,
                             tuple((None,) * len(row) for row in actions))
    center = readings[0] if 0 in readings else (float(np.mean(list(readings.values()))) if readings else 0.)
    margin = 8 * hypot(settings.noise.shared_sd, settings.noise.node_sd)
    if any(action.sampled for node in tree.nodes for action in node.actions):
        margin = max(margin, WorldModel.tail_margin(settings.world_sd))
    spread = max((abs(reading - center) for reading in readings.values()), default=0.)
    radius = max(12., spread + margin)
    axis = center + ((np.arange(value_bins) + .5) / value_bins - .5) * (2 * radius)
    return _infer(tree, settings, readings, exact_states, exact_actions, axis, (center - radius, center + radius),
                  bias_bins, keep_distributions)


def _infer(tree, settings, readings, exact_states, exact_actions, axis, bounds, bias_bins, keep_distributions):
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
        node = tree.nodes[i]
        messages = []
        for j, action in enumerate(node.actions):
            if (i, j) in exact_actions:
                messages.append(None)
            elif action.sampled:
                backup = WorldBackup(model, action.children,
                                     {c: chance_drift @ up[c] for c in action.children if c not in exact_states},
                                     exact_states)
                worlds[i, j] = backup
                messages.append(np.broadcast_to(backup.upward, shape))
            else:
                messages.append(deterministic_drift @ up[action.children[0]])
        action_up[i] = messages
        if i in exact_states:
            continue
        likelihood = 1.
        if i in readings:
            residual = (readings[i] - axis - bias) / settings.noise.node_sd
            log_weight = -.5 * residual**2
            likelihood = np.exp(log_weight - log_weight.max())
        likelihoods[i] = likelihood
        active = [j for j, message in enumerate(messages) if message is not None]
        if len(active) > 1:
            fork = _Fork(axis, _active_logits(node, active), settings)
            mass, normalizers[i] = fork.upward([messages[j] for j in active])
        else:
            mass = messages[active[0]] if active else np.ones(shape)
        up[i] = _rescale(mass * likelihood)

    down = {} if 0 in exact_states else {0: np.broadcast_to(bias_weight, shape)}
    bias_context = {0: bias_weight}
    states, actions, action_world_sd = {}, {}, {}
    state_mass, action_mass = {}, {}
    def finish_action(i, j, action, message):
        estimate, mass = _summarize(values, message * action_up[i][j], keep_distributions)
        spread = worlds[i, j].spread_mean(message) if action.sampled else None
        if action.sampled:
            down.update((child, _rescale(chance_drift.T @ m)) for child, m in worlds[i, j].downward(message))
            child_b = _rescale(chance_drift.T @ (message * action_up[i][j]).sum(axis=1))[:, None]
            for child in action.children:
                if child in exact_states:
                    bias_context[child] = child_b
        else:
            down[action.children[0]] = _rescale(deterministic_drift.T @ message)
        return estimate, mass, spread

    for i in tree.order:
        node = tree.nodes[i]
        if i in exact_states:
            states[i] = Estimate(exact_states[i], 0.)
            state_mass[i] = ()
            if not node.actions:
                actions[i] = action_mass[i] = action_world_sd[i] = ()
                continue
            b_prior = bias_context.pop(i, bias_weight)
            row_actions, row_mass, row_spread = [], [], []
            for j, action in enumerate(node.actions):
                if (i, j) in exact_actions:
                    estimate, mass, spread = Estimate(exact_actions[i, j], 0.), (), None
                    bias_context[action.children[0]] = _rescale(deterministic_drift.T @ b_prior)
                elif _has_proper_evidence(tree, exact_states, action):
                    estimate, mass, spread = finish_action(i, j, action, np.broadcast_to(b_prior, shape))
                else:
                    estimate, mass, spread = None, (), None
                row_actions.append(estimate)
                row_mass.append(mass)
                row_spread.append(spread)
            actions[i], action_mass[i], action_world_sd[i] = tuple(row_actions), tuple(row_mass), tuple(row_spread)
            continue
        if i not in down:
            states[i] = None
            state_mass[i] = ()
            actions[i] = (None,) * len(node.actions)
            action_mass[i] = ((),) * len(node.actions)
            action_world_sd[i] = (None,) * len(node.actions)
            continue
        outside = down.pop(i)
        states[i], state_mass[i] = _summarize(values, outside * up[i], keep_distributions)
        if not node.actions:
            actions[i] = action_mass[i] = action_world_sd[i] = ()
            continue
        context = _rescale(outside * likelihoods[i] / normalizers.get(i, 1.))
        active = [j for j in range(len(node.actions)) if (i, j) not in exact_actions]
        if len(active) > 1:
            fork = _Fork(axis, _active_logits(node, active), settings)
            active_down = dict(zip(active, fork.downward(context, [action_up[i][j] for j in active])))
        else:
            active_down = {active[0]: context}
        row_actions, row_mass, row_spread = [], [], []
        for j, action in enumerate(node.actions):
            if (i, j) in exact_actions:
                estimate, mass, spread = Estimate(exact_actions[i, j], 0.), (), None
            else:
                estimate, mass, spread = finish_action(i, j, action, active_down[j])
            row_actions.append(estimate)
            row_mass.append(mass)
            row_spread.append(spread)
        actions[i], action_mass[i], action_world_sd[i] = tuple(row_actions), tuple(row_mass), tuple(row_spread)
    ids = range(len(states))
    distributions = (GridDistributions(tuple(values.tolist()), tuple(state_mass[i] for i in ids),
                                       tuple(action_mass[i] for i in ids), tuple(axis.tolist()), exact_states or None)
                     if keep_distributions else None)
    return GridPosterior(tuple(states[i] for i in ids), tuple(actions[i] for i in ids), distributions,
                         tuple(action_world_sd[i] for i in ids))
