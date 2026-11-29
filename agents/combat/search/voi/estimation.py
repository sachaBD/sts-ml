"""Local model: action value = policy anchor + shared state error + action error."""
from dataclasses import dataclass
from functools import lru_cache
from math import exp, fsum, isfinite, pi, sqrt

import numpy as np

_HERMITE_Z, _HERMITE_WEIGHT = np.polynomial.hermite_e.hermegauss(48)
_HERMITE_WEIGHT /= _HERMITE_WEIGHT.sum()
_MIN_ACTION_SD, _MAX_ACTION_SD = 1e-5, .5


@dataclass(frozen=True)
class ObservationModel:
    shared_sd: float = .04
    nn_sd: float = .05
    world_sd: float = .12
    unknown_chance_probability: float = .5
    # Expected regret of a node's prior move: exp(log_regret_scale) * (v(1 - v) + 1e-4) ** regret_power.
    log_regret_scale: float = -3.151
    regret_power: float = .679

    def __post_init__(self):
        scales = (self.shared_sd, self.nn_sd, self.world_sd)
        if any(not isfinite(sd) or sd <= 0 for sd in scales):
            raise ValueError('observation model scales must be finite and positive')
        if not 0 <= self.unknown_chance_probability <= 1:
            raise ValueError('invalid first-probe chance probability')
        if not isfinite(self.log_regret_scale) or not isfinite(self.regret_power) or self.regret_power < 0:
            raise ValueError('invalid expected-regret model')

    def expected_regret(self, state_value: float) -> float:
        v = probability(state_value)
        return exp(self.log_regret_scale) * (v * (1 - v) + 1e-4) ** self.regret_power

    def action_sd(self, state_value: float, anchors: tuple[float, ...]) -> float:
        """Action error SD at which resolving every action is worth the node's expected regret."""
        return matched_action_sd(anchors, self.expected_regret(state_value))


def _normal_cdf(x: np.ndarray) -> np.ndarray:
    # Abramowitz & Stegun 7.1.26; absolute error below 1.5e-7.
    t = 1 / (1 + .3275911 * np.abs(x) / sqrt(2))
    poly = t * (.254829592 + t * (-.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    tail = .5 * poly * np.exp(-x * x / 2)
    return np.where(x >= 0, 1 - tail, tail)


def decision_gain(anchors: tuple[float, ...], sd: float) -> float:
    """E[max_a (anchor_a + sd Z_a)] - max_a anchor_a for independent standard normals Z_a."""
    mu = np.asarray(anchors, dtype=float)
    lead = (mu[:, None] - mu[None, :]) / sd
    beats = _normal_cdf(lead[:, :, None] + _HERMITE_Z)
    beats[np.arange(len(mu)), np.arange(len(mu))] = 1.
    best_mass = beats.prod(axis=1)
    return float((((mu[:, None] + sd * _HERMITE_Z) * best_mass) @ _HERMITE_WEIGHT).sum() - mu.max())


@lru_cache(maxsize=1 << 14)
def matched_action_sd(anchors: tuple[float, ...], regret: float) -> float:
    if len(anchors) < 2:
        # A node without a choice is priced like two tied actions: E[max(Z1, Z2)] = 1 / sqrt(pi).
        return min(_MAX_ACTION_SD, max(_MIN_ACTION_SD, regret * sqrt(pi)))
    lo, hi = _MIN_ACTION_SD, _MAX_ACTION_SD
    if decision_gain(anchors, lo) >= regret:
        return lo
    if decision_gain(anchors, hi) <= regret:
        return hi
    for _ in range(30):
        mid = sqrt(lo * hi)
        lo, hi = (mid, hi) if decision_gain(anchors, mid) < regret else (lo, mid)
    return sqrt(lo * hi)


@dataclass(frozen=True)
class MeanVariance:
    mean: float
    variance: float


@dataclass(frozen=True)
class ActionEvidence:
    initial_value: float
    continuation_value: float
    observation_variance: float


@dataclass(frozen=True)
class ActionEstimate:
    play_value: float
    latent_value: MeanVariance


def probability(value: float) -> float:
    return min(1., max(0., value))


def unresolved_prior(value: float) -> float:
    # A bounded forecast with mean exactly zero or one would never revise this move.
    return min(1. - 1e-3, max(1e-3, value))


def shared_state_error(anchors: tuple[float, ...], evidence: tuple[ActionEvidence | None, ...],
                       model: ObservationModel, action_variance: float) -> MeanVariance:
    # Integrate out the action error. Each action contributes one likelihood,
    # regardless of how many worlds were combined into its observation.
    residuals = tuple((obs.initial_value - anchor, 1 / (action_variance + obs.observation_variance))
                      for anchor, obs in zip(anchors, evidence, strict=True) if obs is not None)
    posterior_precision = 1 / model.shared_sd**2 + fsum(precision for _, precision in residuals)
    posterior_mean = fsum(error * precision for error, precision in residuals) / posterior_precision
    return MeanVariance(posterior_mean, 1 / posterior_precision)


def estimate_action(anchor: float, shared: MeanVariance, evidence: ActionEvidence | None,
                    action_variance: float) -> ActionEstimate:
    prior_mean = anchor + shared.mean
    if evidence is None:
        mean = unresolved_prior(prior_mean)
        return ActionEstimate(mean, MeanVariance(mean, action_variance + shared.variance))

    observation_weight = action_variance / (action_variance + evidence.observation_variance)
    prior_weight = 1 - observation_weight
    mean = prior_weight * prior_mean + observation_weight * evidence.initial_value
    variance = prior_weight * action_variance + prior_weight**2 * shared.variance
    play_value = prior_weight * prior_mean + observation_weight * evidence.continuation_value
    return ActionEstimate(probability(play_value), MeanVariance(probability(mean), variance))


def estimate_actions(anchors: tuple[float, ...], evidence: tuple[ActionEvidence | None, ...],
                     model: ObservationModel, action_sd: float) -> tuple[ActionEstimate, ...]:
    shared = shared_state_error(anchors, evidence, model, action_sd**2)
    return tuple(estimate_action(anchor, shared, obs, action_sd**2)
                 for anchor, obs in zip(anchors, evidence, strict=True))
