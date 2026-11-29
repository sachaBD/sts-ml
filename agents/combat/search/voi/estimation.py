"""Local model: action value = policy anchor + shared state error + action error."""
from dataclasses import dataclass
from math import fsum, isfinite


@dataclass(frozen=True)
class ObservationModel:
    shared_sd: float = .04
    action_sd: float = .04
    nn_sd: float = .05
    world_sd: float = .12
    unknown_chance_probability: float = .5

    def __post_init__(self):
        scales = (self.shared_sd, self.action_sd, self.nn_sd, self.world_sd)
        if any(not isfinite(sd) or sd <= 0 for sd in scales):
            raise ValueError('observation model scales must be finite and positive')
        if not 0 <= self.unknown_chance_probability <= 1:
            raise ValueError('invalid first-probe chance probability')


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
                       model: ObservationModel) -> MeanVariance:
    # Integrate out the action error. Each action contributes one likelihood,
    # regardless of how many worlds were combined into its observation.
    residuals = tuple((obs.initial_value - anchor, 1 / (model.action_sd**2 + obs.observation_variance))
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
                     model: ObservationModel) -> tuple[ActionEstimate, ...]:
    shared = shared_state_error(anchors, evidence, model)
    return tuple(estimate_action(anchor, shared, obs, model.action_sd**2)
                 for anchor, obs in zip(anchors, evidence, strict=True))
