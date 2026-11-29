"""Point estimates from raw search evidence, independent of the VOI belief."""
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cache
from graphlib import TopologicalSorter
from math import fsum, isfinite

from .tree import Edge, Node, SearchTree, Step, WorldSample


@dataclass(frozen=True)
class ObservationModel:
    """Probability-space deviations around the NN value/policy anchors."""
    shared_sd: float = .04
    action_sd: float = .04
    nn_sd: float = .05
    world_sd: float = .12
    unknown_chance_probability: float = .5

    def __post_init__(self):
        if any(not isfinite(s) or s <= 0 for s in (self.shared_sd, self.action_sd, self.nn_sd, self.world_sd)):
            raise ValueError('observation model scales must be finite and positive')
        if not 0 <= self.unknown_chance_probability <= 1:
            raise ValueError('invalid first-probe chance probability')


@dataclass(frozen=True)
class BackupConfig:
    prior_scale: float = .03
    chance_prior_count: float = 7.
    observation_model: ObservationModel | None = None

    def __post_init__(self):
        if not isfinite(self.prior_scale) or self.prior_scale < 0:
            raise ValueError('prior scale must be finite and nonnegative')
        if not isfinite(self.chance_prior_count) or self.chance_prior_count < 0:
            raise ValueError('chance prior count must be finite and nonnegative')


@dataclass(frozen=True)
class NodeEstimate:
    value: float
    action_values: tuple[float, ...]  # In the corresponding node's edge order.
    signal_means: tuple[float, ...] = ()
    signal_variances: tuple[float, ...] = ()


@dataclass(frozen=True)
class TreeEstimate:
    nodes: tuple[NodeEstimate, ...]  # Indexed by the raw DAG's node IDs.

    @property
    def root_values(self) -> tuple[float, ...]:
        return self.nodes[0].action_values


def action_value_prior(state_value: float, logit_gap: float, prior_scale: float) -> float:
    """Anchor an action at the NN state value, discounted by its logit gap from the leader."""
    return min(1., max(0., state_value + prior_scale * logit_gap))


def shrink_chance_mean(prior_mean: float, outcomes: Sequence[float], prior_count: float) -> float:
    """Estimate the mean outcome, counting the prior as `prior_count` samples."""
    return (prior_count * prior_mean + fsum(outcomes)) / (prior_count + len(outcomes))


def _estimate_action(state_value: float, edge: Edge, children: Mapping[int, NodeEstimate],
                     config: BackupConfig) -> float:
    """Use a deterministic result directly; average sampled outcomes against the action prior."""
    if edge.child is not None:
        return children[edge.child].value
    if edge.outcome_value is not None:
        return edge.outcome_value
    prior = action_value_prior(state_value, edge.logit_gap, config.prior_scale)
    if not edge.samples:
        return prior
    outcomes = [sample.value if sample.child is None else children[sample.child].value
                for sample in edge.samples.values()]
    return shrink_chance_mean(prior, outcomes, config.chance_prior_count)


def _bounded_prior(value: float) -> float:
    return min(1. - 1e-3, max(1e-3, value))


def _correlated_node(node, edges, children, raw_values, config):
    model = config.observation_model
    action_var = model.action_sd**2
    nn_var = model.nn_sd**2
    world_var = model.world_sd**2
    anchors = [_bounded_prior(action_value_prior(node.value, e.logit_gap, config.prior_scale)) for e in edges]
    precision = 1 / model.shared_sd**2
    weighted_error = 0.
    evidence = []
    for edge, anchor in zip(edges, anchors):
        if edge.samples:
            samples = tuple(edge.samples.values())
            n = len(samples)
            raw = fsum(sample.value for sample in samples) / n
            backed = fsum(s.value if s.child is None else children[s.child].value for s in samples) / n
            noise = world_var / n + nn_var * sum(not s.exact for s in samples) / n**2
        elif edge.child is not None:
            raw, backed, noise = raw_values[edge.child], children[edge.child].value, nn_var
        elif edge.outcome_value is not None:
            raw = backed = edge.outcome_value
            noise = 0. if edge.exact else nn_var
        else:
            evidence.append(None)
            continue
        # One likelihood per edge: draws share the same latent action residual.
        weight = 1 / (action_var + noise)
        precision += weight
        weighted_error += weight * (raw - anchor)
        evidence.append((raw, backed, noise))

    offset = weighted_error / precision
    actions, means, variances = [], [], []
    for anchor, signal in zip(anchors, evidence):
        prior = anchor + offset
        if signal is None:
            mean = value = _bounded_prior(prior)
            variance = action_var + 1 / precision
        else:
            raw, backed, noise = signal
            gain = action_var / (action_var + noise)
            mean = (1 - gain) * prior + gain * raw
            value = (1 - gain) * prior + gain * backed
            variance = action_var * (1 - gain) + (1 - gain)**2 / precision
        actions.append(min(1., max(0., value)))
        means.append(min(1., max(0., mean)))
        variances.append(variance)
    return NodeEstimate(max(actions, default=node.value), tuple(actions), tuple(means), tuple(variances))


def _estimate_node(node, children, raw_values, config, edges=None):
    edges = node.edges if edges is None else edges
    if config.observation_model is not None:
        return _correlated_node(node, edges, children, raw_values, config)
    action_values = tuple(_estimate_action(node.value, edge, children, config) for edge in edges)
    return NodeEstimate(max(action_values, default=node.value), action_values)


def estimate_tree(tree: SearchTree, config: BackupConfig = BackupConfig()) -> TreeEstimate:
    """Estimate each state once, after its continuations, without changing the raw DAG."""
    dependencies = {node.id: [child for edge in node.edges for child in edge.children()]
                    for node in tree.nodes}
    estimates = {}
    raw_values = tuple(node.value for node in tree.nodes)
    for node_id in TopologicalSorter(dependencies).static_order():
        estimates[node_id] = _estimate_node(tree.nodes[node_id], estimates, raw_values, config)
    return TreeEstimate(tuple(estimates[node.id] for node in tree.nodes))


def root_after_eval(tree: SearchTree, config: BackupConfig, base: TreeEstimate, step: Step,
                    observed_value: float, *, chance: bool | None = None, exact: bool = False) -> NodeEstimate:
    """Back up a synthetic observation with the same estimator used for recorded evidence."""
    parent = tree.nodes[step.node_id]
    edge = parent.edges[step.edge_idx]
    chance = step.kind == 'sample' if chance is None else chance
    if chance and parent.world < 0:
        sample = WorldSample(observed_value, exact=exact)
        revised_edge = replace(edge, samples={**edge.samples, step.world: sample})
    else:
        revised_edge = replace(edge, outcome_value=observed_value, exact=exact, sampled_in_bound_world=chance)
    revised_edges = list(parent.edges)
    revised_edges[step.edge_idx] = revised_edge
    affected = set(tree.ancestors(step.node_id))
    raw_values = tuple(node.value for node in tree.nodes)

    @cache
    def recompute(node_id):
        if node_id not in affected:
            return base.nodes[node_id]
        node = tree.nodes[node_id]
        edges = revised_edges if node_id == step.node_id else node.edges
        children = {child: recompute(child) for edge in edges for child in edge.children()}
        return _estimate_node(node, children, raw_values, config, edges)

    return recompute(0)
