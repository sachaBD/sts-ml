"""Value one observation by the decisions it could change."""
from collections.abc import Iterable
from dataclasses import dataclass
from math import exp, fsum, sqrt

import numpy as np

from .tree_estimates import EstimateConfig, TreeEstimate, forecast_root_values
from .tree import SearchTree, Step


@dataclass(frozen=True)
class ProbePrediction:
    signal_mean: float
    signal_sd: float
    thinking: tuple[float, ...]


@dataclass(frozen=True)
class PossibleObservation:
    value: float
    probability: float
    exact: bool = False


def predict_probe(tree: SearchTree, step: Step, base: TreeEstimate, config: EstimateConfig) -> ProbePrediction:
    node = tree.nodes[step.node_id]
    model = config.observation_model
    latent = base.nodes[node.id].latent_values[step.edge_idx]
    variance = latent.variance + model.nn_sd**2
    if step.kind == 'sample':
        variance += model.world_sd**2
    return ProbePrediction(
        signal_mean=latent.mean,
        signal_sd=sqrt(variance),
        thinking=node.thinking,
    )


def validate_forecast(results: tuple[PossibleObservation, ...], expected_observation: float) -> None:
    in_bounds = all(0 <= r.value <= 1 and 0 <= r.probability <= 1 for r in results)
    total_weight = fsum(r.probability for r in results)
    weighted_value = fsum(r.probability * r.value for r in results)
    if not (in_bounds and abs(total_weight - 1) <= 1e-9
            and abs(weighted_value - expected_observation) <= 1e-9):
        raise ValueError('eval forecast must be a probability distribution centered on the expected observation')


def expected_root_uplift(tree: SearchTree, config: EstimateConfig, base: TreeEstimate,
                         step: Step, results: tuple[PossibleObservation, ...]) -> float:
    stop_now = base.nodes[0].value

    outcomes = tuple(result for result in results if result.probability > 0)
    values = {}
    for exact in {result.exact for result in outcomes}:
        signals = tuple(result.value for result in outcomes if result.exact == exact)
        values[exact] = iter(forecast_root_values(tree, config, base, step, signals, exact=exact))
    return fsum(result.probability * (next(values[result.exact]) - stop_now) for result in outcomes)


def expected_probe_uplift(tree: SearchTree, config: EstimateConfig, base: TreeEstimate,
                          step: Step, thinking_weights: tuple[float, ...]) -> float:
    prediction = predict_probe(tree, step, base, config)
    results = tuple(possible_observations(prediction, thinking_weights))
    validate_forecast(results, prediction.signal_mean)
    return expected_root_uplift(tree, config, base, step, results)


def possible_observations(prediction: ProbePrediction, thinking_weights: tuple[float, ...] = ()
                          ) -> Iterable[PossibleObservation]:
    spread_multiplier = 1.
    if thinking_weights and len(prediction.thinking) == len(thinking_weights):
        log_scale = fsum(value * weight for value, weight in zip(prediction.thinking, thinking_weights))
        spread_multiplier = exp(min(3., max(-3., log_scale)))

    for value, weight in _bounded_normal(prediction.signal_mean, prediction.signal_sd * spread_multiplier):
        yield PossibleObservation(value, weight)


# Positive nodes of a standard-normal quadrature rule, plus its center.
_NORMAL_Z, _NORMAL_WEIGHT = np.polynomial.hermite_e.hermegauss(9)
_NORMAL_WEIGHT /= fsum(_NORMAL_WEIGHT)


def _bounded_normal(center, sd):
    for z, weight in zip(_NORMAL_Z, _NORMAL_WEIGHT):
        if z == 0:
            yield center, float(weight)
        elif z > 0:
            down, up = min(center, float(z) * sd), min(1 - center, float(z) * sd)
            if down == 0 or up == 0:
                yield center, 2 * float(weight)
            else:
                # Preserve the mean when a surprise reaches a probability boundary.
                yield center - down, 2 * float(weight) * up / (down + up)
                yield center + up, 2 * float(weight) * down / (down + up)
