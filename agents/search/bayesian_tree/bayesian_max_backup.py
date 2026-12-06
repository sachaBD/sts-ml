"""Tree, observations and settings for Bayesian max backup."""

from dataclasses import dataclass, field
from math import isfinite


@dataclass(frozen=True)
class Evaluation:
    value: float
    logits: tuple[float, ...] = ()
    value_logit: float | None = None
    exact_terminal: bool = False


@dataclass(frozen=True, init=False)
class ActionNode:
    children: tuple[int, ...]
    sampled: bool

    def __init__(self, *children: int, sampled: bool = False):
        if not children or not all(isinstance(child, int) for child in children):
            raise ValueError('expected at least one successor state ID')
        if not sampled and len(children) != 1:
            raise ValueError('a deterministic action has exactly one successor')
        object.__setattr__(self, 'children', tuple(dict.fromkeys(children)))
        object.__setattr__(self, 'sampled', sampled)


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
        return tuple(child for action in self.actions for child in action.children)


@dataclass(frozen=True)
class Tree:
    # Indexed states; their actions are stored in logit order. Actions may share a successor (a transposition).
    nodes: tuple[Node, ...]
    order: tuple[int, ...] = field(init=False, repr=False)

    def __post_init__(self):
        if not self.nodes:
            raise ValueError('expected a root at node 0')
        indegree = [0] * len(self.nodes)
        for node in self.nodes:
            if node.evaluation is not None:
                value, logits = node.evaluation.value, node.evaluation.logits
                if len(logits) != len(node.actions) or not all(map(isfinite, (value, *logits))):
                    raise ValueError('expected a finite value and one finite logit per action')
                reading = node.evaluation.value_logit
                if reading is not None and not isfinite(reading):
                    raise ValueError('expected a finite value logit')
                if node.evaluation.exact_terminal and (node.actions or value not in (0., 1.) or reading is not None):
                    raise ValueError('an exact terminal must be a win or loss with no actions or value logit')
            for child in node.children:
                if not 0 <= child < len(self.nodes):
                    raise ValueError('unknown successor state')
                if node.evaluation is None and self.nodes[child].evaluation is not None:
                    raise ValueError('evaluated node below an unevaluated node')
                indegree[child] += 1
        if indegree[0]:
            raise ValueError('the root cannot be a successor')
        # Parents before children; a state shared by several actions is listed once.
        order = [0]
        for node_id in order:
            for child in self.nodes[node_id].children:
                indegree[child] -= 1
                if not indegree[child]:
                    order.append(child)
        if len(order) != len(self.nodes):
            raise ValueError('expected every state reachable from the root, without cycles')
        object.__setattr__(self, 'order', tuple(order))


@dataclass(frozen=True)
class Noise:
    shared_sd: float
    node_sd: float
    # Between a state's shared error and that of each sampled world, or of a deterministic successor.
    chance_correlation: float = 1.
    deterministic_correlation: float = 1.

    def __post_init__(self):
        if not isfinite(self.shared_sd) or not isfinite(self.node_sd) or self.shared_sd < 0 or self.node_sd <= 0:
            raise ValueError('invalid noise scales')
        if not (0 <= self.chance_correlation <= 1 and 0 <= self.deterministic_correlation <= 1):
            raise ValueError('shared error correlations must be in [0, 1]')


@dataclass(frozen=True)
class Settings:
    noise: Noise
    logit_gap_scale: float = .40
    gap_sd: float = .80
    world_sd: float = 1.

    def __post_init__(self):
        if (not all(map(isfinite, (self.logit_gap_scale, self.gap_sd, self.world_sd)))
                or self.logit_gap_scale < 0 or self.gap_sd <= 0 or self.world_sd <= 0):
            raise ValueError('invalid inference settings')


@dataclass(frozen=True)
class Estimate:
    mean: float
    sd: float
