"""Point estimates from raw search evidence, independent of the VOI belief."""
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cache
from math import fsum, isfinite

from .estimation import (ActionEvidence, MeanVariance, ObservationModel, estimate_actions,
                         probability, unresolved_prior)
from .tree import Edge, Node, SearchTree, Step, WorldSample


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
    latent_values: tuple[MeanVariance, ...] = ()


@dataclass(frozen=True)
class TreeEstimate:
    nodes: tuple[NodeEstimate, ...]  # Indexed by the raw DAG's node IDs.

    @property
    def root_values(self) -> tuple[float, ...]:
        return self.nodes[0].action_values


def action_value_prior(state_value: float, logit_gap: float, prior_scale: float) -> float:
    """Anchor an action at the NN state value, discounted by its logit gap from the leader."""
    return probability(state_value + prior_scale * logit_gap)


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
    outcomes = tuple(continuation_value(s.value, s.child, children) for s in edge.samples.values())
    return shrink_chance_mean(prior, outcomes, config.chance_prior_count)


def continuation_value(value: float, child: int | None, children: Mapping[int, NodeEstimate]) -> float:
    return value if child is None else children[child].value


def action_evidence(edge: Edge, children: Mapping[int, NodeEstimate], raw_values: Sequence[float],
                    model: ObservationModel) -> ActionEvidence | None:
    if edge.samples:
        samples = tuple(edge.samples.values())
        count = len(samples)
        initial_mean = fsum(sample.value for sample in samples) / count
        backed_mean = fsum(continuation_value(s.value, s.child, children) for s in samples) / count
        world_variance = model.world_sd**2 / count
        nn_variance = model.nn_sd**2 * sum(not s.exact for s in samples) / count**2
        return ActionEvidence(initial_mean, backed_mean, world_variance + nn_variance)
    if edge.child is not None:
        return ActionEvidence(raw_values[edge.child], children[edge.child].value, model.nn_sd**2)
    if edge.outcome_value is not None:
        variance = 0. if edge.exact else model.nn_sd**2
        return ActionEvidence(edge.outcome_value, edge.outcome_value, variance)
    return None


def _estimate_node(node: Node, edges: Sequence[Edge], children: Mapping[int, NodeEstimate],
                   raw_values: Sequence[float], config: BackupConfig) -> NodeEstimate:
    model = config.observation_model
    if model is None:
        values = tuple(_estimate_action(node.value, edge, children, config) for edge in edges)
        return NodeEstimate(max(values, default=node.value), values)

    anchors = tuple(unresolved_prior(action_value_prior(node.value, edge.logit_gap, config.prior_scale))
                    for edge in edges)
    evidence = tuple(action_evidence(edge, children, raw_values, model) for edge in edges)
    actions = estimate_actions(anchors, evidence, model)
    values = tuple(action.play_value for action in actions)
    return NodeEstimate(max(values, default=node.value), values, tuple(a.latent_value for a in actions))


def _node_estimator(tree: SearchTree, config: BackupConfig, *,
                    edge_overrides: Mapping[int, Sequence[Edge]] | None = None,
                    unchanged: Mapping[int, NodeEstimate] | None = None) -> Callable[[int], NodeEstimate]:
    edge_overrides = {} if edge_overrides is None else edge_overrides
    unchanged = {} if unchanged is None else unchanged
    raw_values = tuple(node.value for node in tree.nodes)

    @cache
    def estimate(node_id):
        if node_id in unchanged:
            return unchanged[node_id]
        node = tree.nodes[node_id]
        edges = edge_overrides.get(node_id, node.edges)
        children = {child: estimate(child) for edge in edges for child in edge.children()}
        return _estimate_node(node, edges, children, raw_values, config)

    return estimate


def estimate_tree(tree: SearchTree, config: BackupConfig = BackupConfig()) -> TreeEstimate:
    estimate = _node_estimator(tree, config)
    return TreeEstimate(tuple(estimate(node.id) for node in tree.nodes))


def edge_with_observation(parent: Node, step: Step, observed_value: float, *,
                          chance: bool, exact: bool) -> Edge:
    edge = parent.edges[step.edge_idx]
    if chance and parent.world < 0:
        sample = WorldSample(observed_value, exact=exact)
        return replace(edge, samples={**edge.samples, step.world: sample})
    return replace(edge, outcome_value=observed_value, exact=exact, sampled_in_bound_world=chance)


def root_after_eval(tree: SearchTree, config: BackupConfig, base: TreeEstimate, step: Step,
                    observed_value: float, *, chance: bool | None = None, exact: bool = False) -> NodeEstimate:
    """Back up a synthetic observation with the same estimator used for recorded evidence."""
    parent = tree.nodes[step.node_id]
    chance = step.kind == 'sample' if chance is None else chance
    revised_edge = edge_with_observation(parent, step, observed_value, chance=chance, exact=exact)
    revised_edges = list(parent.edges)
    revised_edges[step.edge_idx] = revised_edge
    affected = set(tree.ancestors(step.node_id))
    unchanged = {node.id: base.nodes[node.id] for node in tree.nodes if node.id not in affected}
    estimate = _node_estimator(tree, config, edge_overrides={parent.id: revised_edges}, unchanged=unchanged)
    return estimate(0)
