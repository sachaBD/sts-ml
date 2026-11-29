"""Point estimates from raw search evidence, independent of the VOI belief."""
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from graphlib import TopologicalSorter
from math import fsum, isfinite

from .tree import Edge, Node, SearchTree


@dataclass(frozen=True)
class BackupConfig:
    prior_scale: float = .03
    chance_prior_count: float = 7.

    def __post_init__(self):
        if not isfinite(self.prior_scale) or self.prior_scale < 0:
            raise ValueError('prior scale must be finite and nonnegative')
        if not isfinite(self.chance_prior_count) or self.chance_prior_count <= 0:
            raise ValueError('chance prior count must be finite and positive')


@dataclass(frozen=True)
class NodeEstimate:
    value: float
    action_values: tuple[float, ...]  # In the corresponding node's edge order.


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


def _estimate_node(node: Node, children: Mapping[int, NodeEstimate], config: BackupConfig) -> NodeEstimate:
    """Back up the best retained action, or use the raw value if there are no actions."""
    action_values = tuple(_estimate_action(node.value, edge, children, config) for edge in node.edges)
    return NodeEstimate(max(action_values, default=node.value), action_values)


def estimate_tree(tree: SearchTree, config: BackupConfig = BackupConfig()) -> TreeEstimate:
    """Estimate each state once, after its continuations, without changing the raw DAG."""
    dependencies = {node.id: [child for edge in node.edges for child in edge.children()]
                    for node in tree.nodes}
    estimates = {}
    for node_id in TopologicalSorter(dependencies).static_order():
        estimates[node_id] = _estimate_node(tree.nodes[node_id], estimates, config)
    return TreeEstimate(tuple(estimates[node.id] for node in tree.nodes))
