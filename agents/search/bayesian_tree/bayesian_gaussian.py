"""Gaussian approximation of the log-odds grid backup, by expectation propagation.

Each state's value and the shared error are jointly Gaussian in log-odds. Readings, deterministic
actions and the error's drift are exact. A choice between actions and a chance action's worlds are
not Gaussian: each is replaced by the Gaussian with the mean and covariance it gives, with its
outside evidence held fixed, and sweeps repeat until the beliefs stop changing.
"""

from dataclasses import dataclass
from functools import cache
from math import pi, sqrt

import numpy as np
from scipy.special import log_ndtr, ndtr

from .bayesian_grid import GridDistributions, GridPosterior, _log_odds_reading
from .bayesian_max_backup import Estimate, Settings, Tree
from .bayesian_world_backup import SPREAD_PRIOR, SPREAD_SCALES, world_centers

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

    def terms(self, children):
        """The fork's log weight per (winner, point), and a function from normalized weights to the
        moments of the state's (value, error) and of each child's (value, error)."""
        def evaluate(value, rest):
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
            log_term = self.log_prior[:, None] + own + (log_loser * off_diagonal).sum(axis=1)
            # Given the winner and the point, a loser's gap is a Gaussian truncated at 0.
            ratio = np.exp(_log_normal(alpha, 1.) - log_cdf)
            gap_mean = np.where(off_diagonal, below + spread * ratio, 0.)
            gap_var = np.where(off_diagonal, spread**2 * np.maximum(1 - alpha * ratio - ratio**2, 0.), 0.)

            def summarize(mass):
                state = _moments(mass, np.broadcast_to(value, mass.shape), 0., rest)
                return [state, *(_moments(mass, value - gap_mean[:, i], gap_var[:, i], rest) for i in range(k))]
            return log_term, summarize
        return evaluate


class _Chance:
    """A chance action's sampled worlds: each world's value is Gaussian around a location set so that the
    worlds' mean win probability is the action's, with a spread shared by the action's worlds."""

    def __init__(self, settings):
        self.spreads = settings.world_sd * SPREAD_SCALES
        self.log_prior = np.log(SPREAD_PRIOR)

    def terms(self, worlds):
        """`worlds` holds each world's message over (value, its state's error), or its exact value."""
        def evaluate(value, rest):
            centers = np.stack([np.interp(value, *_center_table(spread)) for spread in self.spreads])  # [spread, point]
            spread_var = (self.spreads**2)[:, None]
            log_term = np.broadcast_to(self.log_prior[:, None], centers.shape).copy()
            posterior = []
            for world in worlds:
                if not isinstance(world, _Gaussian):
                    # The centers keep the mean win probability, so a known outcome weighs the action's value only.
                    log_term += -np.logaddexp(0., -value if world else value)
                    posterior.append(None)
                    continue
                precision, mean, log_scale = _given_error(world, rest)
                var = 1. / precision
                log_term += log_scale + .5 * np.log(2 * pi * var) + _log_normal(centers - mean, var + spread_var)
                world_var = 1. / (precision + 1. / spread_var)
                posterior.append(((precision * mean + centers / spread_var) * world_var, world_var))

            def summarize(mass):
                action = _moments(mass, np.broadcast_to(value, mass.shape), 0., rest)
                moments = [None if p is None else _moments(mass, p[0], np.broadcast_to(p[1], mass.shape), rest)
                           for p in posterior]
                return [action, *moments, float(self.spreads @ mass.sum(axis=1))]
            return log_term, summarize
        return evaluate


@cache
def _center_table(spread):
    axis = np.linspace(-40., 40., 4001)
    return axis, world_centers(axis, spread)


def _tilted(cavity, terms):
    """Moments under the cavity times a factor, by quadrature on a Gaussian base moved onto the result.
    `terms(value, rest)` gives log weights per (component, point) and a map from normalized weights to moments."""
    mean, cov = cavity.moments()
    settled = 0
    for _ in range(12):
        grid, log_weight = _quadrature(len(mean))
        points = mean + grid @ np.linalg.cholesky(cov).T
        log_term, summarize = terms(points[:, 0], points[:, 1:])
        log_term = log_term + log_weight + cavity.log_density(points)
        mass = np.exp(log_term - log_term.max())
        mass /= mass.sum()
        per_point = mass.sum(axis=0)
        if 1. / (per_point**2).sum() < 4:  # too few points carry the mass: zoom in on the heaviest
            mean, cov = points[per_point.argmax()], cov / 9
            settled = 0
            continue
        results = summarize(mass)
        settled += 1
        if settled == 3:
            break
        mean, cov = results[0]
    return results


def _moments(mass, x_mean, x_var, rest):
    """Mean and covariance of (x, error) when x is Gaussian given each (component, point)."""
    columns = np.concatenate([x_mean[None], np.broadcast_to(rest.T[:, None], (len(rest.T),) + mass.shape)])
    first = (columns * mass).sum(axis=(1, 2))
    second = np.einsum('awq,bwq,wq->ab', columns, columns, mass)
    second[0, 0] += (mass * x_var).sum()
    return first, second - np.outer(first, first)


@cache
def _quadrature(size):
    """Gauss-Hermite points for a standard normal in `size` dimensions, with log weights per unit volume."""
    nodes, weights = np.polynomial.hermite_e.hermegauss(_POINTS)
    grid = np.stack(np.meshgrid(*([nodes] * size), indexing='ij'), axis=-1).reshape(-1, size)
    log_weight = np.log(weights)[np.stack(np.meshgrid(*([np.arange(_POINTS)] * size), indexing='ij'),
                                          axis=-1).reshape(-1, size)].sum(axis=1)
    return grid, log_weight + .5 * (grid**2).sum(axis=1)


def _cavity(outside, reading=None):
    """A factor's outside evidence; an EP message may have negative precision, but this must not."""
    cavity = outside if reading is None else outside * reading
    if np.linalg.eigvalsh(cavity.precision).min() > 0:
        return cavity
    return outside.flattened() if reading is None else outside.flattened() * reading


_SUMMARY_NODES, _SUMMARY_WEIGHTS = np.polynomial.hermite_e.hermegauss(40)


def _summarize(belief):
    """Mean and SD in win probability of the value in a belief over (value, error)."""
    mean, cov = belief.moments()
    mean, var = mean[0], cov[0, 0]
    nodes, weights = _SUMMARY_NODES, _SUMMARY_WEIGHTS / _SUMMARY_WEIGHTS.sum()
    probability = 1. / (1. + np.exp(-(mean + sqrt(var) * nodes)))
    expected = float(weights @ probability)
    return Estimate(expected, sqrt(max(float(weights @ probability**2) - expected**2, 0.)))


def _drift(message, rho, shared_sd, *, down):
    """Move a message over (value, error) across an edge where the successor's error is rho times its
    state's plus fresh noise: from the successor's error to its state's, or with `down`, the reverse."""
    if len(message.shift) == 1 or rho == 1:
        return message
    # Over (value, state's error, successor's error), then integrate out the error being left.
    precision, shift = np.zeros((3, 3)), np.zeros(3)
    own = [0, 1] if down else [0, 2]
    precision[np.ix_(own, own)] = message.precision
    shift[own] = message.shift
    precision[1:, 1:] += np.array([[rho**2, -rho], [-rho, 1.]]) / ((1 - rho**2) * shared_sd**2)
    keep, gone = ([0, 2], 1) if down else ([0, 1], 2)
    if precision[gone, gone] <= 1e-12:  # flat in the error being left: nothing links it to the rest
        return _Gaussian(precision[np.ix_(keep, keep)], shift[keep])
    link = precision[keep, gone] / precision[gone, gone]
    return _Gaussian(precision[np.ix_(keep, keep)] - np.outer(link, precision[gone, keep]),
                     shift[keep] - link * shift[gone])


def infer_gaussian_posterior(tree: Tree, settings: Settings, *, sweeps: int = 30, tolerance: float = 1e-6,
                             keep_distributions: bool = False, value_bins: int = 257) -> GridPosterior:
    """Approximately the posterior of `infer_grid_posterior`, for trees whose states all have an NN
    reading, except exact terminals sampled by a chance action.

    With `keep_distributions`, each Gaussian is also given as its mass in `value_bins` log-odds bins
    that cover every belief.
    """
    nodes = tree.nodes
    terminals = {c: nodes[c].evaluation.value for node in nodes for action in node.actions if action.sampled
                 for c in action.children if nodes[c].evaluation is not None and nodes[c].evaluation.exact_terminal}
    if any(node.evaluation is None for node in nodes) or any(
            node.evaluation.exact_terminal for i, node in enumerate(nodes) if i not in terminals):
        raise ValueError('expected an NN reading at every state, or an exact terminal sampled by a chance action')
    successors = [c for node in nodes for c in node.children]
    if len(set(successors)) != len(successors):
        raise ValueError('transpositions are not supported yet')
    noise = settings.noise
    size = 2 if noise.shared_sd else 1

    def drift(action, message, *, down=False):
        rho = noise.chance_correlation if action.sampled else noise.deterministic_correlation
        return _drift(message, rho, noise.shared_sd, down=down)

    direction = np.ones(size)
    readings = {i: _Gaussian(np.outer(direction, direction) / noise.node_sd**2,
                             direction * _log_odds_reading(node.evaluation) / noise.node_sd**2)
                for i, node in enumerate(nodes) if i not in terminals}
    # The root's value is unconstrained; the shared error has its prior.
    prior = _Gaussian(np.diag([0.] + ([noise.shared_sd**-2] if noise.shared_sd else [])), np.zeros(size))
    forks = {i: _Fork(node.evaluation.logits, settings) for i, node in enumerate(nodes) if len(node.actions) > 1}
    chance = _Chance(settings)
    states = [i for i in tree.order if i not in terminals]
    edges = {i: [(i, j) for j in range(len(nodes[i].actions))] for i in states}
    action_of = {edge: nodes[edge[0]].actions[edge[1]] for row in edges.values() for edge in row}

    # Before the first downward pass, outside evidence is the error prior and a broad value prior.
    broad = 1e-2
    start = prior * _Gaussian(np.diag([broad] + [0.] * (size - 1)),
                              np.eye(size)[0] * broad * _log_odds_reading(nodes[0].evaluation))
    outside = {i: prior if i == 0 else start for i in states}  # each state's evidence from outside its subtree
    action_outside = dict.fromkeys(action_of, start)
    up, action_up, below = {}, {}, {}  # below: what a state's actions and their subtrees say about it
    world_sd = {}

    def worlds(edge):
        """Each world's message over (value, the chance action's state's error), or its exact value."""
        action = action_of[edge]
        return [terminals[c] if c in terminals else drift(action, up[c]) for c in action.children]

    previous = None
    for _ in range(sweeps):
        for i in reversed(states):
            for edge in edges[i]:
                action = action_of[edge]
                if action.sampled:
                    cavity = _cavity(action_outside[edge])
                    action_up[edge] = _Gaussian.from_moments(*_tilted(cavity, chance.terms(worlds(edge)))[0]) / cavity
                else:
                    action_up[edge] = drift(action, up[action.children[0]])
            messages = [action_up[edge] for edge in edges[i]]
            if not messages:
                below[i] = _flat(size)
            elif i not in forks:
                below[i] = messages[0]
            else:
                cavity = _cavity(outside[i], readings[i])
                below[i] = _Gaussian.from_moments(*_tilted(cavity, forks[i].terms(messages))[0]) / cavity
            up[i] = readings[i] * below[i]

        posterior, action_posterior = {}, {}
        for i in states:
            posterior[i] = outside[i] * up[i]
            if i in forks:
                cavity = _cavity(outside[i], readings[i])
                messages = [action_up[edge] for edge in edges[i]]
                _, *results = _tilted(cavity, forks[i].terms(messages))
                for j, (edge, result) in enumerate(zip(edges[i], results)):
                    action_outside[edge] = _Gaussian.from_moments(*result) / action_up[edge]
                    if not _usable(action_outside[edge], action_of[edge], readings, drift):
                        # What the rest of the tree says about this action, as a distribution.
                        alone = [None if k == j else message for k, message in enumerate(messages)]
                        action_outside[edge] = _Gaussian.from_moments(*_tilted(cavity, forks[i].terms(alone))[1 + j])
            elif edges[i]:
                action_outside[edges[i][0]] = outside[i] * readings[i]
            for edge in edges[i]:
                action = action_of[edge]
                action_posterior[edge] = action_outside[edge] * action_up[edge]
                if not action.sampled:
                    outside[action.children[0]] = drift(action, action_outside[edge], down=True)
                    continue
                cavity = _cavity(action_outside[edge])
                incoming = worlds(edge)
                state, *results, world_sd[edge] = _tilted(cavity, chance.terms(incoming))
                action_up[edge] = _Gaussian.from_moments(*state) / cavity
                for c, message, result in zip(action.children, incoming, results):
                    if result is not None:
                        outside[c] = drift(action, _Gaussian.from_moments(*result) / message, down=True)
        means = np.array([g.moments()[0][0] for g in (*posterior.values(), *action_posterior.values())])
        if previous is not None and np.abs(means - previous).max() < tolerance:
            break
        previous = means

    estimates = {i: _summarize(posterior[i]) for i in states}
    estimates.update((i, Estimate(value, 0.)) for i, value in terminals.items())
    ids = range(len(nodes))
    distributions = None
    if keep_distributions:
        values = {key: (mean[0], sqrt(cov[0, 0])) for key, (mean, cov) in
                  ((key, belief.moments()) for key, belief in (*posterior.items(), *action_posterior.items()))}
        lo = min(mean - 6 * sd for mean, sd in values.values())
        hi = max(mean + 6 * sd for mean, sd in values.values())
        bin_edges = np.linspace(lo, hi, value_bins + 1)
        axis = (bin_edges[1:] + bin_edges[:-1]) / 2
        mass = {key: tuple(np.diff(ndtr((bin_edges - mean) / sd)).tolist()) for key, (mean, sd) in values.items()}
        distributions = GridDistributions(
            tuple((1. / (1. + np.exp(-axis))).tolist()), tuple(mass.get(i, ()) for i in ids),
            tuple(tuple(mass[edge] for edge in edges.get(i, ())) for i in ids), tuple(axis.tolist()), terminals or None)
    return GridPosterior(
        tuple(estimates[i] for i in ids),
        tuple(tuple(_summarize(action_posterior[edge]) for edge in edges.get(i, ())) for i in ids),
        distributions,
        tuple(tuple(world_sd.get(edge) for edge in edges.get(i, ())) for i in ids))


def _usable(outside, action, readings, drift):
    """Whether an action's outside evidence leaves a proper cavity where it is used next."""
    if action.sampled:
        cavity = outside
    else:
        child = action.children[0]
        cavity = drift(action, outside, down=True) * readings[child]
    return np.linalg.eigvalsh(cavity.precision).min() > 0
