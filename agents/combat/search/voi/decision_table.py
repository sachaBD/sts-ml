"""Enumerate the choices available now in win-probability units."""
from dataclasses import dataclass
from math import isfinite

from .information_value import expected_probe_uplift
from .tree import SearchTree, Step
from .tree_estimates import EstimateConfig, TreeEstimate, estimate_tree


@dataclass(frozen=True)
class PlayRow:
    move: int
    win_probability: float
    score: float  # λ: the minimum expected uplift required to delay play.


@dataclass(frozen=True)
class ProbeRow:
    step: Step
    score: float  # Expected win-probability uplift over playing now.


DecisionRow = PlayRow | ProbeRow


def play_row(tree: SearchTree, estimates: TreeEstimate, price: float) -> PlayRow:
    index = max(range(len(estimates.root_values)), key=estimates.root_values.__getitem__)
    return PlayRow(tree.nodes[0].edges[index].action_idx, estimates.root_values[index], price)


def probe_row(tree: SearchTree, estimates: TreeEstimate, step: Step,
              config: EstimateConfig, thinking_weights: tuple[float, ...]) -> ProbeRow:
    uplift = expected_probe_uplift(tree, config, estimates, step, thinking_weights)
    return ProbeRow(step, 0. if abs(uplift) <= 1e-15 else uplift)


def build_decision_table(tree: SearchTree, price: float, remaining: int, *,
                         config: EstimateConfig = EstimateConfig(),
                         thinking_weights: tuple[float, ...] = ()) -> tuple[DecisionRow, ...]:
    if not isfinite(price) or price < 0:
        raise ValueError('eval price must be finite and nonnegative')
    estimates = estimate_tree(tree, config)
    play = play_row(tree, estimates, price)
    probes = (probe_row(tree, estimates, step, config, thinking_weights)
              for step in tree.frontier()) if remaining > 0 else ()
    return (play, *probes)


def choose_row(rows: tuple[DecisionRow, ...]) -> DecisionRow:
    return max(rows, key=lambda row: (row.score, isinstance(row, PlayRow),
                                     -row.step.depth if isinstance(row, ProbeRow) else 0))
