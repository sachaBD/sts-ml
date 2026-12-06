"""Gaussian approximation of the log-odds grid backup, by expectation propagation.

Each state's value and the shared error are jointly Gaussian in log-odds. Readings and single
actions are exact. A fork's choice rule is not Gaussian: it is replaced by the Gaussian that keeps
the mean and covariance it gives, with its outside evidence held fixed, and sweeps repeat until
the beliefs stop changing.
"""

from dataclasses import dataclass
from functools import cache
from math import pi, sqrt

import numpy as np
from scipy.special import log_ndtr

from .bayesian_grid import GridPosterior, _log_odds_reading
from .bayesian_max_backup import Estimate, Settings, Tree

_POINTS = 12  # quadrature points per dimension


@dataclass(frozen=True)
class _Gaussian:
    """exp(-zᵀ precision z / 2 + shift·z) over z = (value, shared error), or z = (value,)."""
    precision: np.ndarray
    shift: np.ndarray

    def __mul__(self, other):
        return _Gaussian(self.precision + other.precision, self.shift + other.shift)

    def __truediv__(self, other):
        return _Gaussian(self.precision - other.precision, self.shift - other.shift)

    def flattened(self):
        """Flat along any direction in which this message would sharpen with distance from its peak."""
        values, vectors = np.linalg.eigh(self.precision)
        if values.min() >= 0:
            return self
        keep = vectors[:, values > 0]
        return _Gaussian(keep @ np.diag(values[values > 0]) @ keep.T, keep @ (keep.T @ self.shift))

    def moments(self):
        cov = np.linalg.inv(self.precision)
        return cov @ self.shift, cov

    @staticmethod
    def from_moments(mean, cov):
        precision = np.linalg.inv(cov)
        return _Gaussian(precision, precision @ mean)

    def log_density(self, points):
        return -.5 * np.einsum('qi,ij,qj->q', points, self.precision, points) + points @ self.shift


def _flat(size):
    return _Gaussian(np.zeros((size, size)), np.zeros(size))


def _given_error(message, rest):
    """A successor's message as a Gaussian in its value at each shared error: precision, mean, log scale."""
    precision, shift = message.precision, message.shift
    value_precision = max(precision[0, 0], 1e-9)
    mean = (shift[0] - rest @ precision[0, 1:]) / value_precision
    log_scale = (.5 * value_precision * mean**2 + rest @ shift[1:]
                 - .5 * np.einsum('qi,ij,qj->q', rest, precision[1:, 1:], rest))
    return value_precision, mean, log_scale


def _log_normal(x, var):
    return -.5 * (x**2 / var + np.log(2 * pi * var))


class _Fork:
    """A state's choice among actions: the best action's value is the state's value, and each other
    action is below it by a gap whose prior is a Gaussian centred on its logit difference, truncated at 0."""

    def __init__(self, logits, settings):
        centers = settings.logit_gap_scale * np.asarray(logits)
        self.offsets = centers[:, None] - centers  # [winner, loser]
        self.sd = settings.gap_sd
        log_mass = log_ndtr(self.offsets / self.sd)
        np.fill_diagonal(log_mass, 0.)
        # Normalized truncated gaps: a winner's prior is the mass its gaps leave above zero.
        self.log_prior = log_mass.sum(axis=1)
        self.log_prior -= np.logaddexp.reduce(self.log_prior)
        self.log_truncation = log_mass

    def tilted(self, cavity, children):
        """Mean and covariance of the state's (value, error) and of each child's (value, error),
        under the cavity times this fork and its children's messages."""
        base = cavity
        for _ in range(3):  # center the quadrature on the tilted distribution
            moments = self._moments(cavity, children, base)
            base = _Gaussian.from_moments(*moments[0])
        return moments

    def _moments(self, cavity, children, base):
        mean, cov = base.moments()
        grid, log_weight = _quadrature(len(mean))
        points = mean + grid @ np.linalg.cholesky(cov).T
        value, rest = points[:, 0], points[:, 1:]
        log_weight = log_weight + cavity.log_density(points)

        k, sd = len(children), self.sd
        # A child without a message (None) adds no evidence: its value is free, its gaps follow the prior.
        free = np.array([child is None for child in children])
        given = [(1., np.zeros_like(value), np.zeros_like(value)) if child is None else _given_error(child, rest)
                 for child in children]
        precision = np.array([g[0] for g in given])[None, :, None]  # [winner, loser, point]
        child_mean = np.stack([g[1] for g in given])[None]
        log_scale = np.stack([g[2] for g in given])[None]
        offsets = self.offsets[:, :, None]
        var = 1. / precision
        total = var + sd**2
        below = np.where(free[None, :, None], offsets, (sd**2 * (value - child_mean) + var * offsets) / total)
        spread = np.where(free[None, :, None], sd, np.sqrt(var * sd**2 / total))
        alpha = below / spread
        log_cdf = log_ndtr(alpha)
        log_loser = np.where(free[None, :, None], 0., log_scale + .5 * np.log(2 * pi * var)
                             + _log_normal(value - child_mean - offsets, total) + log_cdf
                             - self.log_truncation[:, :, None])
        own = np.where(free[:, None], 0., -.5 * precision[0] * (value - child_mean[0])**2 + log_scale[0])
        off_diagonal = ~np.eye(k, dtype=bool)[:, :, None]
        log_term = self.log_prior[:, None] + own + (log_loser * off_diagonal).sum(axis=1) + log_weight
        mass = np.exp(log_term - log_term.max())  # [winner, point]
        mass /= mass.sum()
        # Given the winner and the point, a loser's gap is a Gaussian truncated at 0.
        ratio = np.exp(_log_normal(alpha, 1.) - log_cdf)
        gap_mean = np.where(off_diagonal, below + spread * ratio, 0.)
        gap_var = np.where(off_diagonal, spread**2 * np.maximum(1 - alpha * ratio - ratio**2, 0.), 0.)

        def moments(x_mean, x_var):
            columns = np.concatenate([x_mean[None], np.broadcast_to(rest.T[:, None], (len(rest.T),) + mass.shape)])
            first = (columns * mass).sum(axis=(1, 2))
            second = np.einsum('awq,bwq,wq->ab', columns, columns, mass)
            second[0, 0] += (mass * x_var).sum()
            return first, second - np.outer(first, first)

        value_by_winner = np.broadcast_to(value, mass.shape)
        state = moments(value_by_winner, np.zeros_like(mass))
        return [state, *(moments(value - gap_mean[:, i], gap_var[:, i]) for i in range(k))]


@cache
def _quadrature(size):
    """Gauss-Hermite points for a standard normal in `size` dimensions, with log weights per unit volume."""
    nodes, weights = np.polynomial.hermite_e.hermegauss(_POINTS)
    grid = np.stack(np.meshgrid(*([nodes] * size), indexing='ij'), axis=-1).reshape(-1, size)
    log_weight = np.log(weights)[np.stack(np.meshgrid(*([np.arange(_POINTS)] * size), indexing='ij'),
                                          axis=-1).reshape(-1, size)].sum(axis=1)
    return grid, log_weight + .5 * (grid**2).sum(axis=1)


def _cavity(outside, reading):
    """A fork's outside evidence; an EP message may have negative precision, but this must not."""
    cavity = outside * reading
    if np.linalg.eigvalsh(cavity.precision).min() > 0:
        return cavity
    return outside.flattened() * reading


_SUMMARY_NODES, _SUMMARY_WEIGHTS = np.polynomial.hermite_e.hermegauss(40)


def _summarize(mean, var):
    nodes, weights = _SUMMARY_NODES, _SUMMARY_WEIGHTS / _SUMMARY_WEIGHTS.sum()
    probability = 1. / (1. + np.exp(-(mean + sqrt(var) * nodes)))
    expected = float(weights @ probability)
    return Estimate(expected, sqrt(max(float(weights @ probability**2) - expected**2, 0.)))


def infer_gaussian_posterior(tree: Tree, settings: Settings, *, sweeps: int = 30,
                             tolerance: float = 1e-6) -> GridPosterior:
    """Approximately the posterior of `infer_grid_posterior`, for trees of evaluated states and
    deterministic actions in which successors share their state's error."""
    nodes = tree.nodes
    if any(action.sampled for node in nodes for action in node.actions):
        raise ValueError('chance actions are not supported yet')
    if any(node.evaluation is None or node.evaluation.exact_terminal for node in nodes):
        raise ValueError('expected an NN reading at every state')
    children = [node.children for node in nodes]
    if len({c for row in children for c in row}) != sum(map(len, children)):
        raise ValueError('transpositions are not supported yet')
    noise = settings.noise
    if noise.shared_sd and noise.deterministic_correlation < 1:
        raise ValueError('shared error drift is not supported yet')

    size = 2 if noise.shared_sd else 1
    direction = np.ones(size)
    readings = [_Gaussian(np.outer(direction, direction) / noise.node_sd**2,
                          direction * _log_odds_reading(node.evaluation) / noise.node_sd**2) for node in nodes]
    # The root's value is unconstrained; the shared error has its prior.
    prior = _Gaussian(np.diag([0.] + ([noise.shared_sd**-2] if noise.shared_sd else [])), np.zeros(size))
    forks = {i: _Fork(node.evaluation.logits, settings) for i, node in enumerate(nodes) if len(node.actions) > 1}

    # Before the first downward pass, a fork's outside evidence is the error prior and a broad value prior.
    broad = 1e-2
    start = prior * _Gaussian(np.diag([broad] + [0.] * (size - 1)),
                              np.eye(size)[0] * broad * _log_odds_reading(nodes[0].evaluation))
    outside = {i: prior if i == 0 else start for i in tree.order}
    below = {}  # what each state's actions and their subtrees say about it
    up = {}
    previous = None
    for _ in range(sweeps):
        for i in reversed(tree.order):
            if not children[i]:
                below[i] = _flat(size)
            elif i not in forks:
                below[i] = up[children[i][0]]
            else:
                cavity = _cavity(outside[i], readings[i])
                state, *_ = forks[i].tilted(cavity, [up[c] for c in children[i]])
                below[i] = (_Gaussian.from_moments(*state) / cavity).flattened()
            up[i] = readings[i] * below[i]
        posterior = {}
        for i in tree.order:
            posterior[i] = outside[i] * up[i]
            if i in forks:
                cavity = _cavity(outside[i], readings[i])
                state, *results = forks[i].tilted(cavity, [up[c] for c in children[i]])
                for j, (c, result) in enumerate(zip(children[i], results)):
                    outside[c] = _Gaussian.from_moments(*result) / up[c]
                    if np.linalg.eigvalsh((outside[c] * readings[c]).precision).min() <= 0:
                        # What the rest of the tree says about this child, as a distribution.
                        alone = [None if k == j else up[k] for k in children[i]]
                        outside[c] = _Gaussian.from_moments(*forks[i].tilted(cavity, alone)[1 + j])
            elif children[i]:
                outside[children[i][0]] = outside[i] * readings[i]
        means = np.array([posterior[i].moments()[0][0] for i in range(len(nodes))])
        if previous is not None and np.abs(means - previous).max() < tolerance:
            break
        previous = means
    states = []
    for i in range(len(nodes)):
        mean, cov = posterior[i].moments()
        states.append(_summarize(mean[0], cov[0, 0]))
    actions = tuple(tuple(states[c] for c in children[i]) for i in range(len(nodes)))
    return GridPosterior(tuple(states), actions, None, tuple((None,) * len(row) for row in actions))
