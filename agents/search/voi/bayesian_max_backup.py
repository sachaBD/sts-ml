"""Tree model and settings for the Bayesian max backup."""

from dataclasses import dataclass, field
from math import isfinite


@dataclass(frozen=True)
class Evaluation:
    value: float
    logits: tuple[float, ...] = ()


@dataclass(frozen=True, init=False)
class ActionNode:
    outcomes: tuple[int, ...]  # successor state IDs
    chance: bool  # the outcomes are sampled worlds, not one certain successor

    def __init__(self, *outcomes: int, chance: bool = False):
        if (not outcomes or not all(isinstance(child, int) for child in outcomes)
                or len(set(outcomes)) != len(outcomes) or (not chance and len(outcomes) != 1)):
            raise ValueError('expected one successor, or distinct sampled worlds for a chance action')
        object.__setattr__(self, 'outcomes', outcomes)
        object.__setattr__(self, 'chance', chance)


@dataclass(frozen=True, init=False)
class Node:
    actions: tuple[ActionNode, ...]
    evaluation: Evaluation | None

    def __init__(self, children: tuple[int, ...] = (), evaluation: Evaluation | None = None,
                 *, actions: tuple[ActionNode, ...] | None = None):
        if actions is not None and children:
            raise ValueError('specify actions or successor IDs, not both')
        object.__setattr__(self, 'actions', tuple(ActionNode(i) for i in children) if actions is None else tuple(actions))
        object.__setattr__(self, 'evaluation', evaluation)

    @property
    def children(self) -> tuple[int, ...]:
        return tuple(child for action in self.actions for child in action.outcomes)


@dataclass(frozen=True)
class Tree:
    nodes: tuple[Node, ...]  # Indexed state nodes; their actions are stored in logit order.
    order: tuple[int, ...] = field(init=False, repr=False)
    leaves: tuple[int, ...] = field(init=False)

    def __post_init__(self):
        if not self.nodes:
            raise ValueError('expected a root at node 0')
        order = [0]
        seen = {0}
        for node_id in order:
            node = self.nodes[node_id]
            if node.evaluation is not None:
                value, logits = node.evaluation.value, node.evaluation.logits
                if len(logits) != len(node.actions) or not all(map(isfinite, logits)) or not 0 <= value <= 1:
                    raise ValueError('expected a win probability and one finite logit per action')
            for child in node.children:
                if not 0 <= child < len(self.nodes) or child in seen:
                    raise ValueError('expected a tree without cycles or shared children')
                if node.evaluation is None and self.nodes[child].evaluation is not None:
                    raise ValueError('evaluated node below an unevaluated node')
                seen.add(child)
                order.append(child)
        if len(order) != len(self.nodes):
            raise ValueError('unreachable nodes')
        object.__setattr__(self, 'order', tuple(order))
        object.__setattr__(self, 'leaves', tuple(i for i, node in enumerate(self.nodes) if not node.children))


@dataclass(frozen=True)
class Noise:
    """Gaussian evaluation errors in log-odds."""
    shared_sd: float  # one offset shared by every evaluation in the tree
    node_sd: float  # each evaluation's own error

    def __post_init__(self):
        if not isfinite(self.shared_sd) or not isfinite(self.node_sd) or self.shared_sd < 0 or self.node_sd <= 0:
            raise ValueError('invalid noise scales')


@dataclass(frozen=True)
class Settings:
    """All scales are in log-odds."""
    noise: Noise
    logit_gap_scale: float = .40  # expected loser gap per unit of policy-logit difference
    gap_sd: float = .80
    world_sd: float = .50  # spread of a chance action's worlds around its location

    def __post_init__(self):
        if (not all(map(isfinite, (self.logit_gap_scale, self.gap_sd, self.world_sd)))
                or self.logit_gap_scale < 0 or self.gap_sd <= 0 or self.world_sd < 0):
            raise ValueError('invalid inference settings')


@dataclass(frozen=True)
class Estimate:
    """Posterior moments of a win probability."""
    mean: float
    sd: float
