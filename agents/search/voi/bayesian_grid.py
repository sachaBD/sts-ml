"""Grid sum-product inference in log-odds over deterministic moves and sampled worlds."""

from dataclasses import dataclass
from math import sqrt

import numpy as np
from scipy.special import expit, logit

from .bayesian_max_backup import Estimate, Settings, Tree

SPAN = 12.  # The value grid covers the root's evaluation ± SPAN log-odds.
READING_LIMIT = 1e-9  # Evaluations are clipped into [READING_LIMIT, 1 - READING_LIMIT].


def _rescale(weights):
    peak = weights.max()
    if not np.isfinite(peak) or peak <= 0:
        raise FloatingPointError('grid inference lost all mass')
    return weights / peak


def _offsets(sd, bins):
    """Shared offsets over ±6 SD and their normalized Gaussian weights."""
    if not sd:
        return np.zeros(1), np.ones(1)
    offsets = np.linspace(-6 * sd, 6 * sd, bins)
    weights = np.exp(-.5 * (offsets / sd)**2)
    return offsets, weights / weights.sum()


class _Resample:
    """Linear interpolation of grid rows at points; zero outside the grid."""

    def __init__(self, grid, points):
        position = (points - grid[0]) / (grid[1] - grid[0])
        self.inside = (position >= 0) & (position <= len(grid) - 1)
        position = np.where(self.inside, position, 0.)
        self.lower = np.minimum(position.astype(int), len(grid) - 2)
        self.upper_weight = position - self.lower

    def __call__(self, rows):
        return self.inside * (rows[:, self.lower] * (1 - self.upper_weight) + rows[:, self.lower + 1] * self.upper_weight)


class _Fork:
    """The winning action equals the parent; each loser sits a Gaussian gap d >= 0 below it."""

    def __init__(self, log_odds, node, settings):
        gap = log_odds[:, None] - log_odds  # parent row, action column
        # Midpoint quadrature over actions at or below the parent, with a half cell at the parent.
        self.quadrature = np.tril(np.ones_like(gap), -1) + .5 * np.eye(len(log_odds))
        self.gap = np.maximum(0., gap)
        self.sd = settings.gap_sd
        logits = node.evaluation.logits if node.evaluation is not None else (0.,) * len(node.actions)
        self.centers = settings.logit_gap_scale * np.asarray(logits)

    def winners(self, action_weights):
        for winner, center in enumerate(self.centers):
            others = [i for i in range(len(self.centers)) if i != winner]
            kernels = [self.quadrature * np.exp(-.5 * ((self.gap - (center - self.centers[i])) / self.sd)**2)
                       for i in others]
            yield winner, others, kernels, [action_weights[i] @ kernel.T for i, kernel in zip(others, kernels)]

    def upward(self, action_weights):
        combined = np.zeros_like(action_weights[0])
        prior_mass = np.zeros(combined.shape[1])
        for winner, _, kernels, messages in self.winners(action_weights):
            combined += action_weights[winner] * np.prod(messages, axis=0)
            prior_mass += np.prod([kernel.sum(axis=1) for kernel in kernels], axis=0)
        if np.any(prior_mass <= 0):
            raise FloatingPointError('grid inference could not normalize the gap prior')
        return combined / prior_mass, prior_mass

    def downward(self, outside, action_weights):
        result = [np.zeros_like(outside) for _ in action_weights]
        for winner, others, kernels, messages in self.winners(action_weights):
            # For each loser, integrate the winner and all *other* losers.
            prefix = [outside * action_weights[winner]]
            for message in messages:
                prefix.append(prefix[-1] * message)
            result[winner] += outside * np.prod(messages, axis=0)
            suffix = 1.
            for j in reversed(range(len(others))):
                result[others[j]] += (prefix[j] * suffix) @ kernels[j]
                suffix = suffix * messages[j]
        return result


class _Worlds:
    """Worlds are Gaussian draws around a chance action's location; its value is their mean win probability."""

    def __init__(self, log_odds, sd):
        if sd:
            kernel = np.exp(-.5 * ((log_odds - log_odds[:, None]) / sd)**2)  # location row, world column
            self.kernel = kernel / kernel.sum(axis=1, keepdims=True)
            points, weights = np.polynomial.hermite_e.hermegauss(32)
            shifted = log_odds[:, None] + sd * points
            value = np.log(expit(shifted) @ weights) - np.log(expit(-shifted) @ weights)
        else:
            self.kernel, value = np.eye(len(log_odds)), log_odds
        # Value is increasing in location: read locations at value grid points, and back.
        self.to_value = _Resample(log_odds, np.interp(log_odds, value, log_odds, left=np.nan, right=np.nan))
        self.to_location = _Resample(log_odds, value)
        self.slope = np.gradient(value, log_odds)

    def upward(self, world_weights):
        return self.to_value(np.prod([weights @ self.kernel.T for weights in world_weights], axis=0))

    def downward(self, outside, world_weights):
        location = self.to_location(outside) * self.slope
        messages = [weights @ self.kernel.T for weights in world_weights]
        return [(location * np.prod(messages[:i] + messages[i + 1:], axis=0)) @ self.kernel
                for i in range(len(messages))]


@dataclass(frozen=True)
class GridDistributions:
    log_odds: tuple[float, ...]
    values: tuple[float, ...]
    states: tuple[tuple[float, ...], ...]
    actions: tuple[tuple[tuple[float, ...], ...], ...]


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


def infer_grid(tree: Tree, settings: Settings, *, value_bins: int = 256,
               bias_bins: int = 64) -> tuple[Estimate, ...]:
    """Return state moments in node ID order."""
    return infer_grid_posterior(tree, settings, value_bins=value_bins, bias_bins=bias_bins).states


def infer_grid_posterior(tree: Tree, settings: Settings, *, value_bins: int = 256,
                         bias_bins: int = 64, keep_distributions: bool = False) -> GridPosterior:
    """Return state and action moments; refine the grid to assess numerical error."""
    if value_bins < 2 or bias_bins < 2:
        raise ValueError('expected at least two bins per grid axis')
    if tree.nodes[0].evaluation is None:
        raise ValueError('expected an evaluated root')
    readings = {i: float(logit(np.clip(node.evaluation.value, READING_LIMIT, 1 - READING_LIMIT)))
                for i, node in enumerate(tree.nodes) if node.evaluation is not None}
    log_odds = readings[0] + np.linspace(-SPAN, SPAN, value_bins)
    values = expit(log_odds)
    offsets, offset_weights = _offsets(settings.noise.shared_sd, bias_bins)
    shape = (len(offsets), value_bins)
    worlds = _Worlds(log_odds, settings.world_sd)
    up, likelihoods, forks, action_up = {}, {}, {}, {}
    for i in reversed(tree.order):
        node = tree.nodes[i]
        likelihood = 1.
        if i in readings:
            log_weight = -.5 * ((readings[i] - offsets[:, None] - log_odds) / settings.noise.node_sd)**2
            likelihood = np.exp(log_weight - log_weight.max())
        likelihoods[i] = likelihood
        messages = [worlds.upward([up[c] for c in action.outcomes]) if action.chance else up[action.outcomes[0]]
                    for action in node.actions]
        action_up[i] = messages
        if len(messages) > 1:
            forks[i] = _Fork(log_odds, node, settings)
            mass, prior_mass = forks[i].upward(messages)
            likelihoods[i] = likelihood / prior_mass
        else:
            mass = messages[0] if messages else np.ones(shape)
        up[i] = _rescale(mass * likelihood)

    # The root's log-odds prior is flat; the offset prior is Gaussian.
    down = {0: np.broadcast_to(offset_weights[:, None], shape)}
    states, actions = {}, {}
    state_mass, action_mass = {}, {}
    for i in tree.order:
        outside = down.pop(i)
        states[i], state_mass[i] = _summarize(values, outside * up[i], keep_distributions)
        node = tree.nodes[i]
        if not node.actions:
            actions[i] = action_mass[i] = ()
            continue
        context = _rescale(outside * likelihoods[i])
        messages = forks[i].downward(context, action_up[i]) if i in forks else (context,)
        actions[i], action_mass[i] = zip(*(_summarize(values, prior * likelihood, keep_distributions)
                                           for prior, likelihood in zip(messages, action_up[i])))
        for action, message in zip(node.actions, messages):
            outcome_messages = (worlds.downward(message, [up[c] for c in action.outcomes]) if action.chance
                                else (message,))
            for child, outcome_message in zip(action.outcomes, outcome_messages):
                down[child] = _rescale(outcome_message)
    ids = range(len(states))
    distributions = (GridDistributions(tuple(log_odds.tolist()), tuple(values.tolist()),
                                       tuple(state_mass[i] for i in ids), tuple(action_mass[i] for i in ids))
                     if keep_distributions else None)
    return GridPosterior(tuple(states[i] for i in ids), tuple(actions[i] for i in ids), distributions)
