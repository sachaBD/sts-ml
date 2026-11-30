"""Local model: action value = policy anchor + shared state error + action error."""
from dataclasses import dataclass
from functools import cache, lru_cache
from math import exp, fsum, isfinite, pi, sqrt

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr, roots_hermitenorm


@dataclass(frozen=True)
class ObservationModel:
    shared_sd: float = .04
    nn_sd: float = .05
    world_sd: float = .12
    fixed_action_sd: float | None = None

    def __post_init__(self):
        scales = (self.shared_sd, self.nn_sd, self.world_sd)
        if self.fixed_action_sd is not None:
            scales += (self.fixed_action_sd,)
        if any(not isfinite(sd) or sd <= 0 for sd in scales):
            raise ValueError('observation model scales must be finite and positive')

    def expected_regret(self, state_value: float) -> float:
        log_regret_scale = -3.151
        regret_power = .679
        v = probability(state_value)
        return exp(log_regret_scale) * (v * (1 - v) + 1e-4) ** regret_power

    def action_sd(self, state_value: float, anchors: tuple[float, ...]) -> float:
        """Action error SD, fixed or matched to the node's expected regret."""
        if self.fixed_action_sd is not None:
            return self.fixed_action_sd
        return matched_action_sd(anchors, self.expected_regret(state_value))


@cache
def _normal_quadrature() -> tuple[np.ndarray, np.ndarray]:
    points, weights = roots_hermitenorm(48)
    return points, weights / weights.sum()


def _decision_gain(anchors: tuple[float, ...], sd: float) -> float:
    """E[max_a (anchor_a + sd Z_a)] - max_a anchor_a for independent standard normals Z_a."""
    points, weights = _normal_quadrature()
    offsets = np.asarray(anchors, dtype=float) - max(anchors)
    gaps = (offsets[:, None] - offsets[None, :]) / sd
    beats = ndtr(gaps[:, :, None] + points)
    actions = np.arange(len(anchors))
    beats[actions, actions] = 1.
    probability_best = beats.prod(axis=1)
    gains = offsets[:, None] + sd * points
    expected_gain = float(((gains * probability_best) @ weights).sum())
    # Quadrature can round a near-zero gain below zero.
    return max(expected_gain, 0.)


@lru_cache(maxsize=1 << 14)
def matched_action_sd(anchors: tuple[float, ...], regret: float) -> float:
    min_sd, max_sd = 1e-5, .5
    if len(anchors) < 2:
        # A node without a choice is priced like two tied actions: E[max(Z1, Z2)] = 1 / sqrt(pi).
        return min(max_sd, max(min_sd, regret * sqrt(pi)))

    def residual(sd: float) -> float:
        return _decision_gain(anchors, sd) - regret

    if residual(min_sd) >= 0:
        return min_sd
    if residual(max_sd) <= 0:
        return max_sd
    return brentq(residual, min_sd, max_sd)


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
    action_variance = action_sd**2
    shared = shared_state_error(anchors, evidence, model, action_variance)
    return tuple(estimate_action(anchor, shared, obs, action_variance)
                 for anchor, obs in zip(anchors, evidence, strict=True))
