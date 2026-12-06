"""Likelihood messages between a chance action and its sampled worlds."""

import numpy as np


def world_kernel(axis, sd):
    # Pick the location whose mean win probability is the action's value.
    # Integrate the sigmoid under a Gaussian, then invert this monotone map.
    points, weights = np.polynomial.hermite.hermgauss(24)
    margin = sd**2 / 2
    locations = np.linspace(axis[0] - margin, axis[-1] + margin, 2 * len(axis))
    sample = locations[:, None] + np.sqrt(2.) * sd * points
    log_weights = np.log(weights)
    means = (np.logaddexp.reduce(log_weights - np.logaddexp(0., -sample), axis=1)
             - np.logaddexp.reduce(log_weights - np.logaddexp(0., sample), axis=1))
    centers = np.interp(axis, means, locations)
    log_kernel = -.5 * ((axis - centers[:, None]) / sd)**2
    kernel = np.exp(log_kernel - log_kernel.max(axis=1, keepdims=True))
    return kernel / kernel.sum(axis=1, keepdims=True)


class WorldModel:
    _scales = np.array([.5, 1., 2.])

    @classmethod
    def tail_margin(cls, world_sd):
        widest = world_sd * cls._scales[-1]
        # Allow for the location shift needed to preserve the mean, and the world tails.
        return widest**2 / 2 + 4 * widest

    def __init__(self, axis, world_sd):
        self.axis = axis
        self.spreads = world_sd * self._scales
        # A prior symmetric around world_sd in log spread.
        self.log_prior = np.log([.25, .5, .25])[:, None, None]
        self.kernels = np.stack([world_kernel(axis, sd) for sd in self.spreads])


class WorldBackup:
    def __init__(self, model, children, up, terminals):
        self.model = model
        self.terminals = terminals
        self.log_terms = {}
        for child in children:
            if child in terminals:
                signed = model.axis if terminals[child] else -model.axis
                self.log_terms[child] = -np.logaddexp(0., -signed)
            else:
                likelihood = up[child][..., None, :, :] @ model.kernels.transpose(0, 2, 1)
                self.log_terms[child] = np.log(np.maximum(likelihood, np.finfo(float).tiny))
        # Worlds from the same action share a spread. Marginalize it only
        # after multiplying their likelihoods. The spread is axis -3; any
        # leading axes condition on shared states' values.
        self.log_mass = model.log_prior + sum(self.log_terms.values())
        marginal = np.logaddexp.reduce(self.log_mass, axis=-3)
        self.upward = np.exp(marginal - marginal.max())

    def spread_mean(self, outside):
        with np.errstate(divide='ignore'):
            context = self.log_mass + np.log(outside)[..., None, :, :]
        mass = np.exp(context - context.max())
        weights = np.moveaxis(mass, -3, 0).reshape(len(self.model.spreads), -1).sum(axis=1)
        return float(self.model.spreads @ weights / weights.sum())

    def downward(self, outside):
        with np.errstate(divide='ignore'):
            log_outside = np.log(outside)[..., None, :, :]
        for child, own in self.log_terms.items():
            if child not in self.terminals:
                # Exclude the child's evidence before marginalizing the spread.
                context = log_outside + (self.log_mass - own)
                yield child, (np.exp(context - context.max()) @ self.model.kernels).sum(axis=-3)
