"""Value one observation by the decisions it could change."""
from collections.abc import Iterable
from dataclasses import dataclass
from math import exp, fsum, isfinite, sqrt

import numpy as np

from .backup import BackupConfig, TreeEstimate, estimate_tree, root_after_eval
from .tree import SearchTree, Step


@dataclass(frozen=True)
class ProbePrediction:
    signal_mean: float
    signal_sd: float
    chance_probability: float
    world_sd: float
    thinking: tuple[float, ...]


@dataclass(frozen=True)
class PossibleObservation:
    value: float
    probability: float
    chance: bool | None = None
    exact: bool = False


@dataclass(frozen=True)
class ProbeValue:
    step: Step
    uplift: float


def predict_probe(tree: SearchTree, step: Step, base: TreeEstimate, config: BackupConfig) -> ProbePrediction:
    node = tree.nodes[step.node_id]
    model = config.observation_model
    latent = base.nodes[node.id].latent_values[step.edge_idx]
    chance_probability = (1. if step.kind == 'sample' else
                          model.unknown_chance_probability if node.world < 0 else 0.)
    return ProbePrediction(
        signal_mean=latent.mean,
        signal_sd=sqrt(latent.variance + model.nn_sd**2),
        chance_probability=chance_probability,
        world_sd=model.world_sd,
        thinking=node.thinking,
    )


def validate_forecast(results: tuple[PossibleObservation, ...], expected_observation: float) -> None:
    in_bounds = all(0 <= r.value <= 1 and 0 <= r.probability <= 1 for r in results)
    total_weight = fsum(r.probability for r in results)
    weighted_value = fsum(r.probability * r.value for r in results)
    if not (in_bounds and abs(total_weight - 1) <= 1e-9
            and abs(weighted_value - expected_observation) <= 1e-9):
        raise ValueError('eval forecast must be a probability distribution centered on the expected observation')


def expected_root_uplift(tree: SearchTree, config: BackupConfig, base: TreeEstimate,
                         step: Step, results: tuple[PossibleObservation, ...]) -> float:
    stop_now = base.nodes[0].value

    def stop_after(result: PossibleObservation) -> float:
        return root_after_eval(tree, config, base, step, result.value,
                               chance=result.chance, exact=result.exact).value

    return fsum(result.probability * (stop_after(result) - stop_now)
                for result in results if result.probability > 0)


def value_of_probe(tree: SearchTree, config: BackupConfig, base: TreeEstimate,
                   step: Step, thinking_weights: tuple[float, ...]) -> ProbeValue:
    prediction = predict_probe(tree, step, base, config)
    results = tuple(possible_observations(prediction, thinking_weights))
    validate_forecast(results, prediction.signal_mean)
    uplift = expected_root_uplift(tree, config, base, step, results)
    return ProbeValue(step, uplift if uplift > 1e-15 else 0.)


def value_of_frontier(tree: SearchTree, config: BackupConfig,
                      thinking_weights: tuple[float, ...] = ()) -> tuple[ProbeValue, ...]:
    base = estimate_tree(tree, config)
    return tuple(value_of_probe(tree, config, base, step, thinking_weights) for step in tree.frontier())


def choose_probe(rows: Iterable[ProbeValue], price: float) -> Step | None:
    if not isfinite(price) or price < 0:
        raise ValueError('eval price must be finite and nonnegative')
    best = max(rows, key=lambda row: (row.uplift, -row.step.depth), default=None)
    return best.step if best is not None and best.uplift > price else None


def possible_observations(prediction: ProbePrediction, thinking_weights: tuple[float, ...] = ()
                          ) -> Iterable[PossibleObservation]:
    spread_multiplier = 1.
    if thinking_weights and len(prediction.thinking) == len(thinking_weights):
        log_scale = fsum(value * weight for value, weight in zip(prediction.thinking, thinking_weights))
        spread_multiplier = exp(min(3., max(-3., log_scale)))

    chance = prediction.chance_probability
    for branch_weight, is_chance in ((1 - chance, False), (chance, True)):
        if branch_weight == 0:
            continue
        variance = prediction.signal_sd**2 + (prediction.world_sd**2 if is_chance else 0.)
        for value, weight in _bounded_normal(prediction.signal_mean, sqrt(variance) * spread_multiplier):
            yield PossibleObservation(value, branch_weight * weight, is_chance)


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
