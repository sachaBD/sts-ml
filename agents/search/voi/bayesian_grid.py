"""Log-odds grid backup for trees with weighted chance outcomes."""

from dataclasses import dataclass
from math import erfc, hypot, log, log1p, pi, sqrt

import numpy as np

from .bayesian_max_backup import Estimate, Settings, Tree
from .bayesian_mean_backup import MeanBackup


def _probability(log_odds):
    return np.exp(-np.logaddexp(0., -log_odds))


def _normal_cdf(x):
    # NumPy only: the explorer runs this module in Pyodide without SciPy.
    return np.array([.5 * erfc(-value / sqrt(2)) for value in x])


def _rescale(weights):
    peak = weights.max()
    if not np.isfinite(peak) or peak <= 0:
        raise FloatingPointError('grid inference lost all mass')
    return weights / peak


def _bias_grid(observed, noise, bins, bounds):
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
    bias = (lower + (np.arange(bins) + .5) * ((upper - lower) / bins))[:, None]
    log_weight = -.5 * (bias / noise.shared_sd)**2
    return bias, np.exp(log_weight - log_weight.max())


def _reading_likelihood(error, noise):
    """Node error density: Gaussian, with the miss share moved to a Cauchy."""
    gaussian = np.exp(-.5 * (error / noise.node_sd)**2) / (sqrt(2 * pi) * noise.node_sd)
    miss = 1 / (pi * noise.miss_scale * (1 + (error / noise.miss_scale)**2))
    return _rescale((1 - noise.miss_prob) * gaussian + noise.miss_prob * miss)


class _Fork:
    def __init__(self, axis, node, settings):
        gap = axis[:, None] - axis
        # A losing action integrates up to the winner, with a half cell at the tie.
        self.quadrature = np.tril(np.ones_like(gap), -1) + .5 * np.eye(len(axis))
        self.gap = np.maximum(0., gap)
        # The bottom cell holds every value below its upper edge.
        self.width = axis[1] - axis[0]
        self.edge = gap[:, 0] - .5 * self.width
        self.settings = settings
        logits = node.evaluation.logits if node.evaluation is not None else (0.,) * len(node.actions)
        self.centers = settings.logit_gap_scale * np.asarray(logits)

    def _kernel(self, center):
        """Loser gap density, unnormalized: a Gaussian of mass sqrt(2 pi) sd, of which the
        blunder share is moved to a half-Cauchy."""
        s = self.settings
        mass = sqrt(2 * pi) * s.gap_sd
        density = ((1 - s.blunder_prob) * np.exp(-.5 * ((self.gap - center) / s.gap_sd)**2)
                   + s.blunder_prob * mass * 2 / (pi * s.blunder_scale * (1 + (self.gap / s.blunder_scale)**2)))
        tail = ((1 - s.blunder_prob) * mass * _normal_cdf((center - self.edge) / s.gap_sd)
                + s.blunder_prob * mass * (1 - 2 / pi * np.arctan(self.edge / s.blunder_scale)))
        kernel = self.quadrature * density
        kernel[1:, 0] = tail[1:] / self.width
        return kernel

    def winners(self, child_weights):
        for winner, center in enumerate(self.centers):
            others = [i for i in range(len(self.centers)) if i != winner]
            kernels = [self._kernel(center - self.centers[i]) for i in others]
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

    def state_median(self, node_id: int) -> float:
        mass = np.asarray(self.states[node_id])
        cdf_at_centers = np.cumsum(mass) - .5 * mass
        if self.log_odds is None:
            return float(np.interp(.5, cdf_at_centers, self.values))
        # The edge cells stand for a loss and a win.
        position = np.interp(.5, cdf_at_centers, np.arange(len(mass)))
        if position in (0, len(mass) - 1):
            return self.values[int(position)]
        return float(_probability(np.interp(position, np.arange(len(mass)), self.log_odds)))


@dataclass(frozen=True)
class GridPosterior:
    states: tuple[Estimate, ...]
    actions: tuple[tuple[Estimate, ...], ...]
    distributions: GridDistributions | None = None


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
    root = tree.nodes[0].evaluation
    if root is None:
        raise ValueError('log-odds inference requires a root evaluation')
    if root.exact_terminal:
        distributions = GridDistributions((root.value,), ((1.,),), ((),))
        return GridPosterior((Estimate(root.value, 0.),), ((),), distributions if keep_distributions else None)
    terminals = {i: node.evaluation.value for i, node in enumerate(tree.nodes)
                 if node.evaluation is not None and node.evaluation.exact_terminal}
    readings = {i: _log_odds_reading(node.evaluation) for i, node in enumerate(tree.nodes)
                if node.evaluation is not None and i not in terminals}
    center = readings[0]
    radius = max(12., max(abs(reading - center) for reading in readings.values())
                 + 8 * hypot(settings.noise.shared_sd, settings.noise.node_sd))
    axis = center + ((np.arange(value_bins) + .5) / value_bins - .5) * (2 * radius)
    return _infer(tree, settings, readings, terminals, axis, (center - radius, center + radius), bias_bins,
                  keep_distributions)


def _infer(tree, settings, readings, terminals, axis, bounds, bias_bins, keep_distributions):
    values = _probability(axis)
    values[[0, -1]] = 0., 1.  # The edge cells hold everything beyond the grid.
    bias, bias_weight = _bias_grid(list(readings.values()), settings.noise, bias_bins, bounds)
    shape = (len(bias), len(axis))
    up, likelihoods, normalizers, means = {}, {}, {}, {}
    action_up = {}
    for i in reversed(tree.order):
        node = tree.nodes[i]
        likelihood = 1.
        if i in readings:
            likelihood = _reading_likelihood(readings[i] - axis - bias, settings.noise)
        elif i in terminals:
            likelihood = np.zeros(len(axis))
            likelihood[-1 if terminals[i] else 0] = 1.
        likelihoods[i] = likelihood
        messages = []
        for j, action in enumerate(node.actions):
            if len(action.outcomes) == 1:
                messages.append(up[action.outcomes[0][0]])
            else:
                children, weights = zip(*action.outcomes)
                mean = MeanBackup(weights, [up[c] for c in children], log_odds=axis)
                means[i, j] = mean
                messages.append(mean.upward)
        action_up[i] = messages
        if len(messages) > 1:
            fork = _Fork(axis, node, settings)
            mass, normalizers[i] = fork.upward(messages)
        else:
            mass = messages[0] if messages else np.ones(shape)
        up[i] = _rescale(mass * likelihood)

    down = {0: np.broadcast_to(bias_weight, shape)}
    states, actions = {}, {}
    state_mass, action_mass = {}, {}
    for i in tree.order:
        outside = down.pop(i)
        states[i], state_mass[i] = _summarize(values, outside * up[i], keep_distributions)
        node = tree.nodes[i]
        if not node.actions:
            actions[i] = action_mass[i] = ()
            continue
        context = _rescale(outside * likelihoods[i] / normalizers.get(i, 1.))
        messages = (context,)
        if len(node.actions) > 1:
            fork = _Fork(axis, node, settings)
            messages = fork.downward(context, action_up[i])
        actions[i], action_mass[i] = zip(*(_summarize(values, prior * likelihood, keep_distributions)
                                           for prior, likelihood in zip(messages, action_up[i])))
        for j, (action, message) in enumerate(zip(node.actions, messages)):
            outcome_messages = means[i, j].downward(message) if (i, j) in means else (message,)
            for (child, _), outcome_message in zip(action.outcomes, outcome_messages):
                down[child] = _rescale(outcome_message)
    ids = range(len(states))
    distributions = (GridDistributions(tuple(values.tolist()), tuple(state_mass[i] for i in ids),
                                       tuple(action_mass[i] for i in ids), tuple(axis.tolist()))
                     if keep_distributions else None)
    return GridPosterior(tuple(states[i] for i in ids), tuple(actions[i] for i in ids), distributions)
