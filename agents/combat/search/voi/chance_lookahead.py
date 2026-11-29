"""Price the option to sample one more world after the next observation."""
from copy import copy
from dataclasses import replace
from math import fsum

from .backup import edge_with_observation, estimate_tree
from .probe_pricing import forecast_context, price_probe, validate_forecast


def tree_with_observation(tree, step, result, *, chance):
    parent = tree.nodes[step.node_id]
    edges = list(parent.edges)
    edges[step.edge_idx] = edge_with_observation(parent, step, result.value, chance=chance, exact=result.exact)
    snapshot = copy(tree)
    snapshot.nodes = list(tree.nodes)
    snapshot.nodes[parent.id] = replace(parent, edges=edges)
    return snapshot


def net_with_optional_resample(tree, config, base, step, forecast, price):
    """E[stop after first + max(0, VOI of next world − λ)] − stop now − λ."""
    context = forecast_context(tree, step, base, config)
    if not context.chance_probability or step.world + 1 >= tree.max_worlds:
        return None
    scenarios = tuple(forecast(context))
    center = context.edge_value if context.signal_mean is None else context.signal_mean
    validate_forecast(scenarios, center)
    stop_now = base.nodes[0].value

    def gain_after_first(result):
        chance = step.kind == 'sample' if result.chance is None else result.chance
        updated = tree_with_observation(tree, step, result, chance=chance)
        after_first = estimate_tree(updated, config)
        continuation = 0.
        if chance:
            next_world = replace(step, world=step.world + 1, kind='sample')
            resample = price_probe(updated, config, after_first, next_world, forecast)
            continuation = max(0., resample.uplift - price)
        return after_first.nodes[0].value - stop_now + continuation

    return fsum(result.probability * gain_after_first(result)
                for result in scenarios if result.probability > 0) - price


def buy_with_resample_option(tree, config, forecast, price, candidates):
    base = estimate_tree(tree, config)
    best_step, best_net = None, 1e-15
    for candidate in candidates:
        net = net_with_optional_resample(tree, config, base, candidate.step, forecast, price)
        if net is not None and net > best_net:
            best_step, best_net = candidate.step, net
    return best_step
