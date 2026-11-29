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
    edge = node.edges[step.edge_idx]
    estimate = base.nodes[node.id]
    action_value = estimate.action_values[step.edge_idx]
    worlds = tuple(sample.value if sample.child is None else base.nodes[sample.child].value
                   for sample in edge.samples.values())
    model = config.observation_model
    latent = estimate.latent_values[step.edge_idx] if model else None
    if step.kind == 'sample':
        chance_probability = 1.
    elif model and node.world < 0:
        chance_probability = model.unknown_chance_probability
    else:
        chance_probability = 0.
    return EvalContext(
        kind=step.kind, state_value=node.value, edge_value=action_value, edge_prior=edge.prior,
        local_gap=estimate.value - action_value, thinking=node.thinking, spent_at_node=node.spent,
        prior_sd=node.prior_sd, world_values=worlds,
        signal_mean=latent.mean if latent else None,
        signal_sd=sqrt(latent.variance + model.nn_sd**2) if latent else 0.,
        chance_probability=chance_probability, world_sd=model.world_sd if model else 0.,
        logit_gap=edge.logit_gap, depth=step.depth,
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
    expected_observation = context.edge_value if context.signal_mean is None else context.signal_mean
    validate_forecast(results, expected_observation)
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
