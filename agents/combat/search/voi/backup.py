"""Point estimates from raw search evidence, independent of the VOI belief."""
from dataclasses import dataclass
from functools import cache
from math import fsum, isfinite

from .tree import SearchTree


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
    def root_values(self):
        return self.nodes[0].action_values


def estimate_tree(tree: SearchTree, config: BackupConfig = BackupConfig()) -> TreeEstimate:
    """Back up the retained actions; retain the existing bound-particle approximation."""
    def estimate_edge(node, edge):
        if edge.child is not None:
            return estimate_node(edge.child).value
        if edge.outcome_value is not None:
            return edge.outcome_value
        anchor = min(1., max(0., node.value + config.prior_scale * edge.logit_gap))
        if not edge.samples:
            return anchor
        # Samples are draws from the outcome distribution, not slots in the search budget.
        values = [s.value if s.child is None else estimate_node(s.child).value
                  for s in edge.samples.values()]
        k = config.chance_prior_count
        return (k * anchor + fsum(values)) / (k + len(values))

    @cache
    def estimate_node(node_id):
        node = tree.nodes[node_id]
        qs = tuple(estimate_edge(node, edge) for edge in node.edges)
        return NodeEstimate(max(qs, default=node.value), qs)

    return TreeEstimate(tuple(estimate_node(node.id) for node in tree.nodes))
