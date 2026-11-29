"""Price a frontier evaluation against stopping at the current tree."""
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from math import exp, fsum, isfinite, sqrt

import numpy as np

from .backup import BackupConfig, estimate_tree, root_after_eval
from .tree import SearchTree, Step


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


@dataclass(frozen=True)
class EvalPrice:
    step: Step
    context: EvalContext
    uplift: float


def price_evals(tree: SearchTree, forecast: Forecast,
                config: BackupConfig = BackupConfig()) -> tuple[EvalPrice, ...]:
    base = estimate_tree(tree, config)
    stop_value = base.nodes[0].value
    rows = []
    for step in tree.frontier():
        node = tree.nodes[step.node_id]
        edge = node.edges[step.edge_idx]
        estimate = base.nodes[node.id]
        edge_value = estimate.action_values[step.edge_idx]
        worlds = tuple(sample.value if sample.child is None else base.nodes[sample.child].value
                       for sample in edge.samples.values())
        model = config.observation_model
        chance = float(step.kind == 'sample')
        if model is not None and node.world < 0 and step.kind != 'sample':
            chance = model.unknown_chance_probability
        context = EvalContext(step.kind, node.value, edge_value, edge.prior,
                              estimate.value - edge_value, node.thinking, node.spent,
                              node.prior_sd, worlds,
                              signal_mean=estimate.signal_means[step.edge_idx] if model else None,
                              signal_sd=sqrt(estimate.signal_variances[step.edge_idx] + model.nn_sd**2) if model else 0.,
                              chance_probability=chance, world_sd=model.world_sd if model else 0.,
                              logit_gap=edge.logit_gap, depth=step.depth)
        results = tuple(forecast(context))
        center = edge_value if context.signal_mean is None else context.signal_mean
        if (any(not 0 <= r.value <= 1 or not 0 <= r.probability <= 1 for r in results)
                or abs(fsum(r.probability for r in results) - 1) > 1e-9
                or abs(fsum(r.probability * r.value for r in results) - center) > 1e-9):
            raise ValueError('eval forecast must be a probability distribution centered on the expected observation')
        uplift = fsum(r.probability * (root_after_eval(tree, config, base, step, r.value, chance=r.chance, exact=r.exact).value - stop_value)
                      for r in results if r.probability > 0)
        rows.append(EvalPrice(step, context, uplift if uplift > 1e-15 else 0.))
    return tuple(sorted(rows, key=lambda row: (-row.uplift, row.step.depth)))


def buy_eval(rows: Iterable[EvalPrice], price: float) -> Step | None:
    if not isfinite(price) or price < 0:
        raise ValueError('eval price must be finite and nonnegative')
    best = max(rows, key=lambda row: (row.uplift, -row.step.depth), default=None)
    return best.step if best is not None and best.uplift > price else None
