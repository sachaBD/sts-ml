"""Gaussian approximation of the log-odds grid backup, by expectation propagation.

Each state's value and the shared error are jointly Gaussian in log-odds. Readings, deterministic
actions and the error's drift are exact. A choice between actions and a chance action's worlds are
not Gaussian: each is replaced by the Gaussian with the mean and covariance it gives, with its
outside evidence held fixed, and sweeps repeat until the beliefs stop changing.

A state reached by several actions (a transposition) is handled as the grid handles it. Messages
between it and its closest dominator carry its value as one more variable, a label, which is
integrated out at the dominator. An action that reaches it has the label's value: a `_Known` message.
"""

from dataclasses import dataclass
from functools import cache
from math import pi, sqrt

import numpy as np
from scipy.special import log_ndtr, logsumexp, ndtr, ndtri_exp

from .bayesian_grid import GridDistributions, GridPosterior, _dominators, _log_odds_reading
from .bayesian_max_backup import Estimate, Settings, Tree
from .bayesian_world_backup import SPREAD_PRIOR, SPREAD_SCALES, world_centers

_POINTS = 12  # quadrature points per dimension
_MAX_DIMENSIONS = 5  # quadrature has _POINTS ** dimensions points
_INNER_NODES, _INNER_WEIGHTS = np.polynomial.legendre.leggauss(32)


@dataclass(frozen=True)
class _Gaussian:
    """exp(-zᵀ precision z / 2 + shift·z) over z = (value, shared error, *labels), or without the error
    when it has no prior. Each label is the value of a shared state, named by its ID."""
    precision: np.ndarray
    shift: np.ndarray
    labels: tuple[int, ...] = ()

    @property
    def base(self):
        return len(self.shift) - len(self.labels)

    def aligned(self, labels):
        """The same message over `labels`, which must include its own; flat in the labels it adds."""
        if labels == self.labels:
            return self
        index = list(range(self.base)) + [self.base + labels.index(label) for label in self.labels]
        size = self.base + len(labels)
        precision, shift = np.zeros((size, size)), np.zeros(size)
        precision[np.ix_(index, index)] = self.precision
        shift[index] = self.shift
        return _Gaussian(precision, shift, labels)

    def _pair(self, other):
        labels = tuple(sorted(set(self.labels) | set(other.labels)))
        return self.aligned(labels), other.aligned(labels), labels

    def __mul__(self, other):
        a, b, labels = self._pair(other)
        return _Gaussian(a.precision + b.precision, a.shift + b.shift, labels)

    def __truediv__(self, other):
        a, b, labels = self._pair(other)
        return _Gaussian(a.precision - b.precision, a.shift - b.shift, labels)

    def flattened(self):
        """Flat along any direction in which this message would sharpen with distance from its peak."""
        values, vectors = np.linalg.eigh(self.precision)
        if values.min() >= 0:
            return self
        keep = vectors[:, values > 0]
        return _Gaussian(keep @ np.diag(values[values > 0]) @ keep.T, keep @ (keep.T @ self.shift), self.labels)

    def proper(self):
        """Whether this is a proper Gaussian in the value, the error, and each label it says anything about."""
        used = [k for k in range(len(self.shift)) if k < self.base or np.any(self.precision[k])]
        return np.linalg.eigvalsh(self.precision[np.ix_(used, used)]).min() > 0

    def _merged(self, keep, drop):
        """Precision and shift once coordinate `drop` is the same variable as `keep` and is removed."""
        rest = [k for k in range(len(self.shift)) if k != drop]
        embed = np.eye(len(self.shift))[:, rest]
        embed[drop, rest.index(keep)] = 1.
        return embed.T @ self.precision @ embed, embed.T @ self.shift

    def tie(self, label):
        """This message once the label is known to be the value."""
        if label not in self.labels:
            return self
        precision, shift = self._merged(0, self.base + self.labels.index(label))
        return _Gaussian(precision, shift, tuple(x for x in self.labels if x != label))

    def to_label(self, label):
        """This message once the value is known to be the label: over the label, flat in the value."""
        message = self.aligned(tuple(sorted(set(self.labels) | {label})))
        precision, shift = message._merged(message.base + message.labels.index(label), 0)
        size = len(message.shift)
        full, full_shift = np.zeros((size, size)), np.zeros(size)
        full[1:, 1:], full_shift[1:] = precision, shift
        return _Gaussian(full, full_shift, message.labels)

    def marginal(self, labels, *, force=False):
        """Integrate out the labels not in `labels`. None if this is not proper in them, unless `force`,
        which first makes it flat where it would sharpen with distance."""
        gone = [self.base + k for k, label in enumerate(self.labels) if label not in labels]
        if not gone:
            return self
        keep = [k for k in range(len(self.shift)) if k not in gone]
        message = self.flattened() if force else self
        precision = message.precision[np.ix_(gone, gone)]
        if np.linalg.eigvalsh(precision).min() <= 1e-12:
            if not force:
                return None
            precision = precision + 1e-12 * np.eye(len(gone))
        link = np.linalg.solve(precision, message.precision[np.ix_(gone, keep)])
        return _Gaussian(message.precision[np.ix_(keep, keep)] - message.precision[np.ix_(keep, gone)] @ link,
                         message.shift[keep] - link.T @ message.shift[gone],
                         tuple(label for label in self.labels if label in labels))

    def moments(self):
        cov = np.linalg.inv(self.precision)
        return cov @ self.shift, cov

    @staticmethod
    def from_moments(mean, cov, labels=()):
        # A floor on the variance: a value can equal a label's for certain.
        precision = np.linalg.inv(cov + 1e-9 * np.eye(len(cov)))
        return _Gaussian(precision, precision @ mean, labels)

    def log_density(self, points):
        return -.5 * np.einsum('qi,ij,qj->q', points, self.precision, points) + points @ self.shift


@dataclass(frozen=True)
class _Known:
    """A message about an action or world whose value is the label's: `weight` holds the rest, flat in
    the value."""
    label: int
    weight: _Gaussian


def _flat(size):
    return _Gaussian(np.zeros((size, size)), np.zeros(size))


def _rest_of(mean, cov, labels):
    """The Gaussian with these moments over (value, rest), keeping only the rest: flat in the value."""
    precision = np.zeros((len(mean),) * 2)
    precision[1:, 1:] = np.linalg.inv(cov[1:, 1:])
    shift = np.zeros(len(mean))
    shift[1:] = precision[1:, 1:] @ mean[1:]
    return _Gaussian(precision, shift, labels)


def _joined(outside, inside):
    """The belief about one value from what is outside it and what is inside it."""
    if isinstance(inside, _Known):
        outside = outside.weight if isinstance(outside, _Known) else outside
        return (outside * inside.weight).tie(inside.label)
    return outside * inside


def _one_value(messages):
    """The actions' messages as one, when every action has the same label's value; else None."""
    if len(messages) == 1:
        return messages[0]
    if not all(isinstance(m, _Known) and m.label == messages[0].label for m in messages):
        return None
    weight = messages[0].weight
    for message in messages[1:]:
        weight = weight * message.weight
    return _Known(messages[0].label, weight)


def _settled(message, previous):
    """`message`, unless it gives its value no positive precision: a parent's choice or chance action
    integrates its value at each point of the rest. Then the previous message, or this one made flat
    where it would sharpen with distance."""
    if message.precision[0, 0] > 1e-9:
        return message
    if previous is not None:
        return previous
    return message.flattened()


def _given_error(message, rest):
    """A successor's message as a Gaussian in its value at each rest point: precision, mean, log scale."""
    precision, shift = message.precision, message.shift
    value_precision = max(precision[0, 0], 1e-9)
    mean = (shift[0] - rest @ precision[0, 1:]) / value_precision
    log_scale = (.5 * value_precision * mean**2 + rest @ shift[1:]
                 - .5 * np.einsum('qi,ij,qj->q', rest, precision[1:, 1:], rest))
    return value_precision, mean, log_scale


def _log_normal(x, var):
    return -.5 * (x**2 / var + np.log(2 * pi * var))


def _prepared(cavity, children):
    """The cavity times the known children's weights, and the children, over every label any of them uses;
    and a proper Gaussian to start quadrature from."""
    messages = [c.weight if isinstance(c, _Known) else c for c in children if isinstance(c, (_Gaussian, _Known))]
    labels = tuple(sorted(set(cavity.labels).union(*(m.labels for m in messages),
                                                    (c.label for c in children if isinstance(c, _Known)))))
    folded = cavity.aligned(labels)
    aligned = []
    for child in children:
        if isinstance(child, _Known):
            folded = folded * child.weight
            child = _Known(child.label, child.weight.aligned(labels))
        elif isinstance(child, _Gaussian):
            child = child.aligned(labels)
        aligned.append(child)
    if np.linalg.eigvalsh(folded.precision).min() > 0:
        return folded, aligned, labels, folded.moments()
    # Flat in some label: start as if each child's value were the state's.
    start = folded
    for child in aligned:
        if isinstance(child, _Gaussian):
            start = start * child
    values, vectors = np.linalg.eigh(start.precision)
    mean = vectors @ np.where(values > 1e-9, vectors.T @ start.shift / np.where(values > 1e-9, values, 1.), 0.)
    return folded, aligned, labels, (mean, vectors @ np.diag(1. / np.maximum(values, 1e-2)) @ vectors.T)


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
        """The moments of the state's (value, rest) and of each Gaussian child's; None for other children."""
        folded, aligned, labels, start = _prepared(cavity, children)
        if any(isinstance(child, _Known) for child in aligned):
            return _tilted(folded, self._known_terms(folded, aligned, labels), start, rest_only=True), labels
        return _tilted(folded, self._terms(aligned), start), labels

    def _terms(self, children):
        """The fork's log weight per (winner, point), and a function from normalized weights to the
        moments of the state's (value, rest) and of each child's (value, rest)."""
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

    def _known_terms(self, cavity, children, labels):
        """As `_terms`, when some children are `_Known`: points cover only the rest (error and labels), and
        the state's value is integrated at each point. Its value is then a known child's, if that child
        wins, or else at least every known child's."""
        k, sd, offset = len(children), self.sd, cavity.base - 1

        def evaluate(rest):
            count = len(rest)
            cavity_precision, cavity_mean, cavity_scale = _given_error(cavity, rest)
            known = {i: rest[:, offset + labels.index(c.label)] for i, c in enumerate(children)
                     if isinstance(c, _Known)}
            given = {i: _given_error(c, rest) for i, c in enumerate(children) if isinstance(c, _Gaussian)}
            floor = np.max(np.stack(list(known.values())), axis=0)
            log_terms, value_moments, child_moments = [], [], []
            for w in range(k):
                if w in known:
                    value, log_step = known[w][:, None], np.zeros((count, 1))
                else:
                    # Integrate the value over [floor, inf), on nodes placed by a Gaussian close to the integrand.
                    precision, weighted = cavity_precision, cavity_precision * cavity_mean
                    for i in range(k):
                        if i == w and i in given:
                            precision, weighted = precision + given[i][0], weighted + given[i][0] * given[i][1]
                        elif i != w and i in known:
                            precision += 1. / sd**2
                            weighted = weighted + (known[i] + self.offsets[w, i]) / sd**2
                        elif i != w and i in given:
                            var = 1. / given[i][0] + sd**2
                            precision += 1. / var
                            weighted = weighted + (given[i][1] + self.offsets[w, i]) / var
                    center, scale = weighted / precision, 1. / sqrt(precision)
                    log_tail = np.maximum(log_ndtr((center - floor) / scale), -1e5)
                    log_v = log_tail[:, None] + np.log((_INNER_NODES + 1) / 2)
                    value = center[:, None] - scale * ndtri_exp(log_v)
                    log_step = (log_tail[:, None] + np.log(_INNER_WEIGHTS / 2)
                                - _log_normal(value - center[:, None], scale**2))
                log_f = -.5 * cavity_precision * (value - cavity_mean[:, None])**2
                if w in given:
                    precision, mean, scale_w = given[w]
                    log_f = log_f - .5 * precision * (value - mean[:, None])**2 + scale_w[:, None]
                means, seconds = [], []
                for i in range(k):
                    if i == w:
                        means.append(value)
                        seconds.append(value**2)
                        continue
                    gap_offset = self.offsets[w, i]
                    if i in known:
                        other = known[i][:, None]
                        # As on the grid, a loser exactly at the winner's value (the same shared state) counts half.
                        tie = np.log(.5) if w in known and children[i].label == children[w].label else 0.
                        log_f = log_f + np.where(value >= other, _log_normal(value - other - gap_offset, sd**2)
                                                 - self.log_truncation[w, i] + tie, -np.inf)
                        means.append(np.broadcast_to(other, value.shape))
                        seconds.append(means[-1]**2)
                        continue
                    if i in given:
                        precision, mean, scale_i = given[i]
                        var = 1. / precision
                        total = var + sd**2
                        below = (sd**2 * (value - mean[:, None]) + var * gap_offset) / total
                        spread = sqrt(var * sd**2 / total)
                        log_f = log_f + (scale_i[:, None] + .5 * np.log(2 * pi * var)
                                         + _log_normal(value - mean[:, None] - gap_offset, total)
                                         + log_ndtr(below / spread) - self.log_truncation[w, i])
                    else:  # free: its gap follows the prior
                        below, spread = np.full(value.shape, gap_offset), sd
                    alpha = below / spread
                    ratio = np.exp(_log_normal(alpha, 1.) - log_ndtr(alpha))
                    loser = value - (below + spread * ratio)
                    means.append(loser)
                    seconds.append(loser**2 + spread**2 * np.maximum(1 - alpha * ratio - ratio**2, 0.))
                log_weight = log_f + log_step
                total = logsumexp(log_weight, axis=1)
                weight = np.exp(log_weight - np.where(np.isfinite(total), total, 0.)[:, None])
                log_terms.append(self.log_prior[w] + cavity_scale + total)
                value_moments.append(_conditional(weight, value, value**2))
                child_moments.append([_conditional(weight, m, s) for m, s in zip(means, seconds)])

            def summarize(mass):
                state = _moments(mass, *map(np.stack, zip(*value_moments)), rest)
                children_moments = [None if i in known else
                                    _moments(mass, *map(np.stack, zip(*(row[i] for row in child_moments))), rest)
                                    for i in range(k)]
                return [state, *children_moments]
            return np.stack(log_terms), summarize
        return evaluate


def _conditional(weight, first, second):
    """Mean and variance of a quantity at each point, from its first and second moments per node."""
    mean = (weight * first).sum(axis=1)
    return mean, np.maximum((weight * second).sum(axis=1) - mean**2, 0.)


class _Chance:
    """A chance action's sampled worlds: each world's value is Gaussian around a location set so that the
    worlds' mean win probability is the action's, with a spread shared by the action's worlds."""

    def __init__(self, settings):
        self.spreads = settings.world_sd * SPREAD_SCALES
        self.log_prior = np.log(SPREAD_PRIOR)

    def tilted(self, cavity, worlds):
        """The moments of the action's (value, rest), of each Gaussian world's, and the expected spread."""
        folded, aligned, labels, start = _prepared(cavity, worlds)
        return _tilted(folded, self._terms(aligned, labels, folded.base - 1), start), labels

    def _terms(self, worlds, labels, offset):
        """`worlds` holds each world's message over (value, rest), its exact value, or a `_Known`."""
        def evaluate(value, rest):
            centers = np.stack([np.interp(value, *_center_table(spread)) for spread in self.spreads])  # [spread, point]
            spread_var = (self.spreads**2)[:, None]
            log_term = np.broadcast_to(self.log_prior[:, None], centers.shape).copy()
            posterior = []
            for world in worlds:
                if isinstance(world, _Known):
                    log_term += _log_normal(centers - rest[:, offset + labels.index(world.label)], spread_var)
                    posterior.append(None)
                    continue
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


def _tilted(cavity, terms, start, *, rest_only=False):
    """Moments under the cavity times a factor, by quadrature on a Gaussian base moved onto the result.
    `terms(value, rest)` gives log weights per (component, point) and a map from normalized weights to
    moments. With `rest_only`, points cover only the rest, and `terms(rest)` includes the cavity."""
    mean, cov = start
    if rest_only:
        mean, cov = mean[1:], cov[1:, 1:]
    if len(mean) > _MAX_DIMENSIONS:
        raise ValueError('too many overlapping transpositions for Gaussian inference; use the grid solver')
    settled, results = 0, None
    for _ in range(12):
        grid, log_weight = _quadrature(len(mean))
        points = mean + grid @ np.linalg.cholesky(cov).T
        if rest_only:
            log_term, summarize = terms(points)
        else:
            log_term, summarize = terms(points[:, 0], points[:, 1:])
            log_term = log_term + cavity.log_density(points)
        log_term = log_term + log_weight
        if not np.isfinite(log_term.max()):
            raise FloatingPointError('Gaussian inference found no weight at its quadrature points')
        mass = np.exp(log_term - log_term.max())
        mass /= mass.sum()
        per_point = mass.sum(axis=0)
        if 1. / (per_point**2).sum() < 4:  # too few points carry the mass: move to the heaviest
            heaviest = per_point.argmax()
            # Zoom in on it, unless it is at the edge of the points: then the mass may lie beyond.
            if np.abs(grid[heaviest]).max() < grid.max():
                cov = cov / 9
            mean = points[heaviest]
            settled = 0
            continue
        results = summarize(mass)
        settled += 1
        if settled == 3:
            break
        mean, cov = results[0]
        if rest_only:
            mean, cov = mean[1:], cov[1:, 1:]
    if results is None:
        raise FloatingPointError('Gaussian inference could not place its quadrature points')
    return results


def _moments(mass, x_mean, x_var, rest):
    """Mean and covariance of (x, rest) when x is Gaussian given each (component, point)."""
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
    if cavity.proper():
        return cavity
    return outside.flattened() if reading is None else outside.flattened() * reading


_SUMMARY_NODES, _SUMMARY_WEIGHTS = np.polynomial.hermite_e.hermegauss(40)


def _summarize(belief):
    """Mean and SD in win probability of the value in a belief over (value, rest)."""
    mean, cov = belief.moments()
    mean, var = mean[0], cov[0, 0]
    nodes, weights = _SUMMARY_NODES, _SUMMARY_WEIGHTS / _SUMMARY_WEIGHTS.sum()
    probability = 1. / (1. + np.exp(-(mean + sqrt(var) * nodes)))
    expected = float(weights @ probability)
    return Estimate(expected, sqrt(max(float(weights @ probability**2) - expected**2, 0.)))


def _drift(message, rho, shared_sd, *, down):
    """Move a message over (value, error, *labels) across an edge where the successor's error is rho times
    its state's plus fresh noise: from the successor's error to its state's, or with `down`, the reverse."""
    if isinstance(message, _Known):
        return _Known(message.label, _drift(message.weight, rho, shared_sd, down=down))
    if message.base == 1 or rho == 1:
        return message
    # Over (value, state's error, successor's error, *labels), then integrate out the error being left.
    size = len(message.shift) + 1
    labels = list(range(3, size))
    own = [0, 1 if down else 2] + labels
    precision, shift = np.zeros((size, size)), np.zeros(size)
    precision[np.ix_(own, own)] = message.precision
    shift[own] = message.shift
    precision[1:3, 1:3] += np.array([[rho**2, -rho], [-rho, 1.]]) / ((1 - rho**2) * shared_sd**2)
    keep, gone = ([0, 2] if down else [0, 1]) + labels, 1 if down else 2
    if precision[gone, gone] <= 1e-12:  # flat in the error being left: nothing links it to the rest
        return _Gaussian(precision[np.ix_(keep, keep)], shift[keep], message.labels)
    link = precision[keep, gone] / precision[gone, gone]
    return _Gaussian(precision[np.ix_(keep, keep)] - np.outer(link, precision[gone, keep]),
                     shift[keep] - link * shift[gone], message.labels)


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

    # A state reached by several actions is shared. The first action to reach it, in parent-first order,
    # carries its evidence; each other ties its own value to the shared state's label. A state whose
    # only action is deterministic has its successor's value, so it takes its successor's label.
    incoming = {}
    for edge, action in action_of.items():
        for c in action.children:
            if c not in terminals:
                incoming.setdefault(c, []).append(edge)
    first = {c: sources[0] for c, sources in incoming.items() if len(sources) > 1}
    label_of = {}
    for i in reversed(states):
        actions = nodes[i].actions
        if len(actions) == 1 and not actions[0].sampled and actions[0].children[0] in label_of:
            label_of[i] = label_of[actions[0].children[0]]
        elif i in first:
            label_of[i] = i
    dominator = _dominators(tree) if first else {}
    closes = {}
    for label in set(label_of.values()):
        closes.setdefault(dominator[label], set()).add(label)

    # Before the first downward pass, outside evidence is the error prior and a broad value prior.
    broad = 1e-2
    start = prior * _Gaussian(np.diag([broad] + [0.] * (size - 1)),
                              np.eye(size)[0] * broad * _log_odds_reading(nodes[0].evaluation))
    outside = {i: prior if i == 0 else start for i in states}  # each state's evidence from outside its subtree
    action_outside = dict.fromkeys(action_of, start)
    up, action_up = {}, {}  # up: a state's reading and what its actions and their subtrees say about it
    world_sd = {}

    def message_up(edge, c):
        """What a successor says about an action's value: a message, a `_Known`, or an exact value."""
        if c in terminals:
            return terminals[c]
        message = drift(action_of[edge], up[c])
        if c not in first:
            return message
        if first[c] != edge:
            return _Known(label_of[c], _flat(size))
        return message if isinstance(message, _Known) else _Known(c, message.to_label(c))

    def open_labels(c):
        message = up[c]
        return set(message.weight.labels) - {message.label} if isinstance(message, _Known) else set(message.labels)

    def send_down(edge, c, message):
        if c in first and first[c] != edge:
            return  # the first action to reach a shared state carries what the others say about it
        if isinstance(message, _Known):
            message = message.weight.tie(message.label)
        if c in label_of:
            message = message.tie(label_of[c])
        outside[c] = message.marginal(open_labels(c)) or message

    def usable(edge, message):
        """Whether an action's outside evidence leaves a proper cavity where it is used next."""
        action = action_of[edge]
        if action.sampled:
            return message.proper()
        return (drift(action, message, down=True) * readings[action.children[0]]).proper()

    previous = None
    for _ in range(sweeps):
        for i in reversed(states):
            for edge in edges[i]:
                action = action_of[edge]
                if action.sampled:
                    cavity = _cavity(action_outside[edge])
                    (state, *_), labels = chance.tilted(cavity, [message_up(edge, c) for c in action.children])
                    action_up[edge] = _settled(_Gaussian.from_moments(*state, labels) / cavity, action_up.get(edge))
                else:
                    action_up[edge] = message_up(edge, action.children[0])
            messages = [action_up[edge] for edge in edges[i]]
            if not messages:
                up[i] = readings[i]
            elif (message := _one_value(messages)) is not None:
                up[i] = (_Known(message.label, readings[i].to_label(message.label) * message.weight)
                         if isinstance(message, _Known) else readings[i] * message)
            else:
                cavity = _cavity(outside[i], readings[i])
                (state, *_), labels = forks[i].tilted(cavity, messages)
                up[i] = _settled(readings[i] * (_Gaussian.from_moments(*state, labels) / cavity), up.get(i))
            if i in closes:
                if isinstance(up[i], _Known) and up[i].label in closes[i]:
                    up[i] = up[i].weight.tie(up[i].label)  # the state's value is the closing label's
                up[i] = up[i].marginal(open_labels(i) - closes[i], force=True)

        posterior, action_posterior = {}, {}
        for i in states:
            posterior[i] = _joined(outside[i], up[i])
            messages = [action_up[edge] for edge in edges[i]]
            if messages and _one_value(messages) is None:
                cavity = _cavity(outside[i], readings[i])
                (state, *results), labels = forks[i].tilted(cavity, messages)
                for j, (edge, message, result) in enumerate(zip(edges[i], messages, results)):
                    if isinstance(message, _Known):
                        action_outside[edge] = _Known(message.label, _rest_of(*state, labels) / message.weight)
                        continue
                    action_outside[edge] = _Gaussian.from_moments(*result, labels) / message
                    if not usable(edge, action_outside[edge]):
                        # What the rest of the tree says about this action, as a distribution.
                        alone = [None if k == j else m for k, m in enumerate(messages)]
                        (_, *alone_results), alone_labels = forks[i].tilted(cavity, alone)
                        action_outside[edge] = _Gaussian.from_moments(*alone_results[j], alone_labels)
            else:
                # Every action has the state's value: each is told the state's evidence and the other actions'.
                for j, edge in enumerate(edges[i]):
                    action_outside[edge] = outside[i] * readings[i]
                    for k, other in enumerate(messages):
                        if k != j:
                            action_outside[edge] = (action_outside[edge] * other.weight).tie(other.label)
            for edge in edges[i]:
                action = action_of[edge]
                action_posterior[edge] = _joined(action_outside[edge], action_up[edge])
                if not action.sampled:
                    send_down(edge, action.children[0], drift(action, action_outside[edge], down=True))
                    continue
                cavity = _cavity(action_outside[edge])
                incoming_worlds = [message_up(edge, c) for c in action.children]
                (state, *results, world_sd[edge]), labels = chance.tilted(cavity, incoming_worlds)
                action_up[edge] = _settled(_Gaussian.from_moments(*state, labels) / cavity, action_up[edge])
                for c, message, result in zip(action.children, incoming_worlds, results):
                    if isinstance(message, _Known):
                        outside_world = _Known(message.label, _rest_of(*state, labels) / message.weight)
                    elif result is not None:
                        outside_world = _Gaussian.from_moments(*result, labels) / message
                    else:
                        continue
                    send_down(edge, c, drift(action, outside_world, down=True))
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
