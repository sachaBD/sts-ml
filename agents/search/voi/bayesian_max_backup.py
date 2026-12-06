"""Tree, observations and settings for Bayesian max backup."""

from dataclasses import dataclass, field
from math import isclose, isfinite


@dataclass(frozen=True)
class Evaluation:
    value: float
    logits: tuple[float, ...] = ()
    value_logit: float | None = None
    exact_terminal: bool = False


@dataclass(frozen=True, init=False)
class ActionNode:
    outcomes: tuple[tuple[int, float], ...]  # (successor state ID, probability)

    def __init__(self, successor: int | None = None, *, outcomes: tuple[tuple[int, float], ...] | None = None):
        if (successor is None) == (outcomes is None):
            raise ValueError('specify either one successor or weighted outcomes')
        weights = {}
        for child, weight in ((successor, 1.),) if outcomes is None else outcomes:
            if not isinstance(child, int) or not isfinite(weight) or weight <= 0:
                raise ValueError('expected integer outcome IDs and positive finite probabilities')
            weights[child] = weights.get(child, 0.) + weight
        total = sum(weights.values())
        if not isclose(total, 1.):
            raise ValueError('outcome probabilities must sum to one')
        object.__setattr__(self, 'outcomes', tuple((child, weight / total) for child, weight in weights.items()))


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
        return tuple(child for action in self.actions for child, _ in action.outcomes)


@dataclass(frozen=True)
class Tree:
    nodes: tuple[Node, ...]  # Indexed state nodes; their actions are stored in logit order.
    order: tuple[int, ...] = field(init=False, repr=False)

    def __post_init__(self):
        if not self.nodes:
            raise ValueError('expected a root at node 0')
        order = [0]
        seen = {0}
        for node_id in order:
            node = self.nodes[node_id]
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
                if not 0 <= child < len(self.nodes) or child in seen:
                    raise ValueError('expected a tree without cycles or shared children')
                if node.evaluation is None and self.nodes[child].evaluation is not None:
                    raise ValueError('evaluated node below an unevaluated node')
                seen.add(child)
                order.append(child)
        if len(order) != len(self.nodes):
            raise ValueError('unreachable nodes')
        object.__setattr__(self, 'order', tuple(order))


@dataclass(frozen=True)
class Noise:
    shared_sd: float
    node_sd: float
    miss_prob: float = .02  # share of a node's error that is a heavy-tailed miss
    miss_scale: float = 2.  # Cauchy scale of a miss, in log-odds

    def __post_init__(self):
        if (not all(map(isfinite, (self.shared_sd, self.node_sd, self.miss_prob, self.miss_scale)))
                or self.shared_sd < 0 or self.node_sd <= 0 or not 0 <= self.miss_prob < 1 or self.miss_scale <= 0):
            raise ValueError('invalid noise scales')


@dataclass(frozen=True)
class Settings:
    noise: Noise
    logit_gap_scale: float = .40
    gap_sd: float = .80
    blunder_prob: float = .05  # share of a loser's gap prior that is a heavy-tailed blunder
    blunder_scale: float = 4.  # half-Cauchy scale of a blunder's gap, in log-odds

    def __post_init__(self):
        if (not all(map(isfinite, (self.logit_gap_scale, self.gap_sd, self.blunder_prob, self.blunder_scale)))
                or self.logit_gap_scale < 0 or self.gap_sd <= 0 or not 0 <= self.blunder_prob < 1
                or self.blunder_scale <= 0):
            raise ValueError('invalid inference settings')


@dataclass(frozen=True)
class Estimate:
    mean: float
    sd: float
