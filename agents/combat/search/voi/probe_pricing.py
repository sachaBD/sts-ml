"""Price a frontier evaluation against stopping at the current tree."""
from collections.abc import Iterable
from dataclasses import dataclass
from math import fsum, isfinite, sqrt

from .backup import BackupConfig, TreeEstimate, estimate_tree, root_after_eval
from .probe_forecast import EvalContext, EvalResult, Forecast
from .tree import SearchTree, Step


@dataclass(frozen=True)
class EvalPrice:
    step: Step
    context: EvalContext
    uplift: float


def forecast_context(tree: SearchTree, step: Step, base: TreeEstimate, config: BackupConfig) -> EvalContext:
    node = tree.nodes[step.node_id]
    model = config.observation_model
    latent = base.nodes[node.id].latent_values[step.edge_idx]
    chance_probability = (1. if step.kind == 'sample' else
                          model.unknown_chance_probability if node.world < 0 else 0.)
    return EvalContext(
        signal_mean=latent.mean,
        signal_sd=sqrt(latent.variance + model.nn_sd**2),
        chance_probability=chance_probability,
        world_sd=model.world_sd,
        thinking=node.thinking,
    )


def validate_forecast(results: tuple[EvalResult, ...], expected_observation: float) -> None:
    in_bounds = all(0 <= r.value <= 1 and 0 <= r.probability <= 1 for r in results)
    total_weight = fsum(r.probability for r in results)
    weighted_value = fsum(r.probability * r.value for r in results)
    if not (in_bounds and abs(total_weight - 1) <= 1e-9
            and abs(weighted_value - expected_observation) <= 1e-9):
        raise ValueError('eval forecast must be a probability distribution centered on the expected observation')


def expected_root_uplift(tree: SearchTree, config: BackupConfig, base: TreeEstimate,
                         step: Step, results: tuple[EvalResult, ...]) -> float:
    stop_now = base.nodes[0].value

    def stop_after(result: EvalResult) -> float:
        return root_after_eval(tree, config, base, step, result.value,
                               chance=result.chance, exact=result.exact).value

    return fsum(result.probability * (stop_after(result) - stop_now)
                for result in results if result.probability > 0)


def price_probe(tree: SearchTree, config: BackupConfig, base: TreeEstimate,
                step: Step, forecast: Forecast) -> EvalPrice:
    context = forecast_context(tree, step, base, config)
    results = tuple(forecast(context))
    validate_forecast(results, context.signal_mean)
    uplift = expected_root_uplift(tree, config, base, step, results)
    return EvalPrice(step, context, uplift if uplift > 1e-15 else 0.)


def price_evals(tree: SearchTree, forecast: Forecast,
                config: BackupConfig = BackupConfig()) -> tuple[EvalPrice, ...]:
    base = estimate_tree(tree, config)
    rows = (price_probe(tree, config, base, step, forecast) for step in tree.frontier())
    return tuple(sorted(rows, key=lambda row: (-row.uplift, row.step.depth)))


def buy_eval(rows: Iterable[EvalPrice], price: float) -> Step | None:
    if not isfinite(price) or price < 0:
        raise ValueError('eval price must be finite and nonnegative')
    best = max(rows, key=lambda row: (row.uplift, -row.step.depth), default=None)
    return best.step if best is not None and best.uplift > price else None
