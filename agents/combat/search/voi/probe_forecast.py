"""Predict the value observation returned by a frontier probe."""
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from math import exp, fsum, sqrt

import numpy as np


@dataclass(frozen=True)
class EvalContext:
    kind: str
    state_value: float
    edge_value: float
    edge_prior: float
    local_gap: float
    thinking: tuple[float, ...]
    spent_at_node: int
    prior_sd: float
    world_values: tuple[float, ...]
    signal_mean: float | None = None
    signal_sd: float = 0.
    chance_probability: float = 0.
    world_sd: float = 0.
    logit_gap: float = 0.
    depth: int = 0


@dataclass(frozen=True)
class EvalResult:
    value: float
    probability: float
    chance: bool | None = None
    exact: bool = False


Forecast = Callable[[EvalContext], Iterable[EvalResult]]

# Positive nodes of a standard-normal quadrature rule, plus its center.
_NORMAL_Z, _NORMAL_WEIGHT = np.polynomial.hermite_e.hermegauss(9)
_NORMAL_WEIGHT /= fsum(_NORMAL_WEIGHT)


@dataclass(frozen=True)
class LocalForecast:
    """Uncalibrated baseline: use local prior uncertainty or sampled-world dispersion."""
    world_sd: float

    def __call__(self, context: EvalContext) -> Iterable[EvalResult]:
        center = context.edge_value
        if context.world_values:
            scatter = fsum((v - center)**2 for v in context.world_values)
            sd = sqrt((self.world_sd**2 + scatter) / (1 + len(context.world_values)))
        else:
            sd = context.prior_sd
        yield from (EvalResult(value, weight) for value, weight in bounded_normal(center, sd))


def bounded_normal(center, sd):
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


@dataclass(frozen=True)
class CorrelatedForecast:
    thinking_weights: tuple[float, ...] = ()

    def __call__(self, context: EvalContext) -> Iterable[EvalResult]:
        stretch = 1.
        if self.thinking_weights and len(context.thinking) == len(self.thinking_weights):
            log_scale = fsum(x * weight for x, weight in zip(context.thinking, self.thinking_weights))
            stretch = exp(min(3., max(-3., log_scale)))
        chance = context.chance_probability
        for prob, is_chance in ((1 - chance, False), (chance, True)):
            if not prob:
                continue
            sd = sqrt(context.signal_sd**2 + (context.world_sd**2 if is_chance else 0.))
            for value, weight in bounded_normal(context.signal_mean, sd * stretch):
                yield EvalResult(value, prob * weight, is_chance)
