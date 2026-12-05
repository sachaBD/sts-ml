"""Grid sum-product inference for deterministic trees of arbitrary arity."""

from math import hypot, sqrt

import numpy as np

from .bayesian_max_backup import Estimate, Settings, Tree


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
        logits = node.evaluation.logits if node.evaluation is not None else (0.,) * len(node.children)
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


def infer_grid(tree: Tree, settings: Settings, *, value_bins: int = 128,
               bias_bins: int = 128) -> tuple[Estimate, ...]:
    """Return all node moments in node ID order; refine the grid to assess error.

    At each fork, sum over which child sets the maximum. Given that child
    and its value, the other children factorize into winner-relative gap
    kernels. Each kernel is Gaussian in the gap, divided by (1 - gap), as in
    the binary reference. The first fork uses the resulting joint density;
    later forks normalize it conditional on their maximum. This recovers
    the reference prior for binary trees and defines a prior for wider ones.
    Settings' adaptive tolerance and subdivision cap do not apply here.
    """
    if value_bins < 2 or bias_bins < 2:
        raise ValueError('expected at least two bins per grid axis')
    values = (np.arange(value_bins) + .5) / value_bins
    bias, bias_weight = _bias_grid(tree, settings.noise, bias_bins)
    shape = (len(bias), len(values))
    first_fork = next((i for i in tree.order if len(tree.nodes[i].children) > 1), None)
    up, likelihoods, normalizers = {}, {}, {}
    for i in reversed(tree.order):
        node = tree.nodes[i]
        likelihood = 1.
        if node.evaluation is not None:
            residual = (node.evaluation.value - values - bias) / settings.noise.node_sd
            log_weight = -.5 * residual**2
            likelihood = np.exp(log_weight - log_weight.max())
        likelihoods[i] = likelihood
        children = node.children
        if len(children) > 1:
            fork = _Fork(values, node, settings, conditional=i != first_fork)
            mass, normalizers[i] = fork.upward([up[c] for c in children])
        else:
            mass = up[children[0]] if children else np.ones(shape)
        up[i] = _rescale(mass * likelihood)

    down = {0: np.broadcast_to(bias_weight, shape)}
    estimates = [None] * len(tree.nodes)
    for i in tree.order:
        outside = down.pop(i)
        marginal = _rescale(outside * up[i]).sum(axis=0)
        marginal /= marginal.sum()
        mean = float(marginal @ values)
        estimates[i] = Estimate(mean, sqrt(marginal @ (values - mean)**2))
        node = tree.nodes[i]
        if len(node.children) == 1:
            down[node.children[0]] = _rescale(outside * likelihoods[i])
        elif node.children:
            context = _rescale(outside * likelihoods[i] / normalizers[i])
            fork = _Fork(values, node, settings, conditional=i != first_fork)
            messages = fork.downward(context, [up[c] for c in node.children])
            down.update((c, _rescale(message)) for c, message in zip(node.children, messages))
    return tuple(estimates)
