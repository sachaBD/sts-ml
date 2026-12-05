"""Grid sum-product inference for trees with weighted chance outcomes."""

from dataclasses import dataclass
from math import hypot, sqrt

import numpy as np

from .bayesian_max_backup import Estimate, Settings, Tree
from .bayesian_mean_backup import MeanBackup


def _rescale(weights):
    peak = weights.max()
    if not np.isfinite(peak) or peak <= 0:
        raise FloatingPointError('grid inference lost all mass')
    return weights / peak


def _bias_grid(tree, noise, bins):
    observed = [node.evaluation.value for node in tree.nodes if node.evaluation is not None]
    if not observed or not noise.shared_sd:
        return np.zeros((1, 1)), np.ones((1, 1))
    # For any fixed assignment of true values, b's conditional mean is in
    # this interval and its conditional SD is constant. Cover all such Gaussians.
    mean = np.mean(observed)
    error_sd = noise.node_sd / sqrt(len(observed))
    total_sd = hypot(error_sd, noise.shared_sd)
    shrinkage = (noise.shared_sd / total_sd)**2
    margin = 8 * (noise.shared_sd / total_sd) * error_sd
    lower, upper = shrinkage * (mean - 1) - margin, shrinkage * mean + margin
    bias = (lower + (np.arange(bins) + .5) * ((upper - lower) / bins))[:, None]
    log_weight = -.5 * (bias / noise.shared_sd)**2
    return bias, np.exp(log_weight - log_weight.max())


class _Fork:
    def __init__(self, values, node, settings, *, conditional):
        self.conditional = conditional
        gap = values[:, None] - values
        # Midpoint quadrature on [0, max] has a half cell at max.
        self.quadrature = np.tril(np.ones_like(gap), -1) + .5 * np.eye(len(values))
        self.quadrature /= len(values)
        if conditional:
            # The interval lengths cancel under conditional normalization.
            self.quadrature /= values[:, None]
        self.gap = np.maximum(0., gap)
        self.quadrature /= 1 - self.gap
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
            if self.conditional:
                prior_mass += np.prod([kernel.sum(axis=1) for kernel in kernels], axis=0)
        if not self.conditional:
            return combined, 1.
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


def infer_grid(tree: Tree, settings: Settings, *, value_bins: int = 128,
               bias_bins: int = 128) -> tuple[Estimate, ...]:
    """Return state moments in node ID order."""
    return infer_grid_posterior(tree, settings, value_bins=value_bins, bias_bins=bias_bins).states


def infer_grid_posterior(tree: Tree, settings: Settings, *, value_bins: int = 128,
                         bias_bins: int = 128, keep_distributions: bool = False) -> GridPosterior:
    """Return state and action moments; refine the grid to assess numerical error."""
    if value_bins < 2 or bias_bins < 2:
        raise ValueError('expected at least two bins per grid axis')
    values = (np.arange(value_bins) + .5) / value_bins
    bias, bias_weight = _bias_grid(tree, settings.noise, bias_bins)
    shape = (len(bias), len(values))
    first_fork = 0
    # Only a chain of deterministic forced moves inherits the root fork prior.
    while len(tree.nodes[first_fork].children) == len(tree.nodes[first_fork].actions) == 1:
        first_fork = tree.nodes[first_fork].children[0]
    up, likelihoods, normalizers, means = {}, {}, {}, {}
    action_up = {}
    for i in reversed(tree.order):
        node = tree.nodes[i]
        likelihood = 1.
        if node.evaluation is not None:
            residual = (node.evaluation.value - values - bias) / settings.noise.node_sd
            log_weight = -.5 * residual**2
            likelihood = np.exp(log_weight - log_weight.max())
        likelihoods[i] = likelihood
        messages = []
        for j, action in enumerate(node.actions):
            if len(action.outcomes) == 1:
                messages.append(up[action.outcomes[0][0]])
            else:
                children, weights = zip(*action.outcomes)
                mean = MeanBackup(weights, [up[c] for c in children])
                means[i, j] = mean
                messages.append(mean.upward)
        action_up[i] = messages
        if len(messages) > 1:
            fork = _Fork(values, node, settings, conditional=i != first_fork)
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
            fork = _Fork(values, node, settings, conditional=i != first_fork)
            messages = fork.downward(context, action_up[i])
        actions[i], action_mass[i] = zip(*(_summarize(values, prior * likelihood, keep_distributions)
                                           for prior, likelihood in zip(messages, action_up[i])))
        for j, (action, message) in enumerate(zip(node.actions, messages)):
            outcome_messages = means[i, j].downward(message) if (i, j) in means else (message,)
            for (child, _), outcome_message in zip(action.outcomes, outcome_messages):
                down[child] = _rescale(outcome_message)
    ids = range(len(states))
    distributions = (GridDistributions(tuple(values.tolist()), tuple(state_mass[i] for i in ids),
                                       tuple(action_mass[i] for i in ids)) if keep_distributions else None)
    return GridPosterior(tuple(states[i] for i in ids), tuple(actions[i] for i in ids), distributions)
