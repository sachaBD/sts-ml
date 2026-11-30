"""Point estimates from raw search evidence, independent of the VOI belief."""
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from math import fsum, isfinite

from .estimation import (ActionEvidence, MeanVariance, ObservationModel, estimate_actions,
                         probability, unresolved_prior)
from .tree import Edge, Node, SearchTree, Step


@dataclass(frozen=True)
class EstimateConfig:
    prior_scale: float = .03
    observation_model: ObservationModel = ObservationModel()

    def __post_init__(self):
        if not isfinite(self.prior_scale) or self.prior_scale < 0:
            raise ValueError('prior scale must be finite and nonnegative')


@dataclass(frozen=True)
class NodeEstimate:
    value: float
    action_values: tuple[float, ...]  # In the corresponding node's edge order.
    latent_values: tuple[MeanVariance, ...]


@dataclass(frozen=True)
class TreeEstimate:
    nodes: tuple[NodeEstimate, ...]  # Indexed by the raw DAG's node IDs.

    @property
    def root_values(self) -> tuple[float, ...]:
        return self.nodes[0].action_values


def action_value_prior(state_value: float, logit_gap: float, prior_scale: float) -> float:
    """Anchor an action at the NN state value, discounted by its logit gap from the leader."""
    return probability(state_value + prior_scale * logit_gap)


def continuation_value(value: float, child: int | None, children: Mapping[int, NodeEstimate]) -> float:
    return value if child is None else children[child].value


def sample_variance(model: ObservationModel, count: int, inexact: int) -> float:
    return model.world_sd**2 / count + model.nn_sd**2 * inexact / count**2


def action_evidence(edge: Edge, children: Mapping[int, NodeEstimate], raw_values: Sequence[float],
                    model: ObservationModel) -> ActionEvidence | None:
    if edge.samples:
        samples = tuple(edge.samples.values())
        count = len(samples)
        initial_mean = fsum(sample.value for sample in samples) / count
        backed_mean = fsum(continuation_value(s.value, s.child, children) for s in samples) / count
        return ActionEvidence(initial_mean, backed_mean, sample_variance(model, count, sum(not s.exact for s in samples)))
    if edge.child is not None:
        return ActionEvidence(raw_values[edge.child], children[edge.child].value, model.nn_sd**2)
    if edge.outcome_value is not None:
        variance = 0. if edge.exact else model.nn_sd**2
        return ActionEvidence(edge.outcome_value, edge.outcome_value, variance)
    return None


def action_anchors(node: Node, config: EstimateConfig) -> tuple[float, ...]:
    return tuple(unresolved_prior(action_value_prior(node.value, edge.logit_gap, config.prior_scale))
                 for edge in node.edges)


def _estimate_node(node: Node, children: Mapping[int, NodeEstimate],
                   raw_values: Sequence[float], config: EstimateConfig) -> NodeEstimate:
    model = config.observation_model
    anchors = action_anchors(node, config)
    evidence = tuple(action_evidence(edge, children, raw_values, model) for edge in node.edges)
    actions = estimate_actions(anchors, evidence, model, model.action_sd(node.value, anchors))
    values = tuple(action.play_value for action in actions)
    return NodeEstimate(max(values, default=node.value), values, tuple(a.latent_value for a in actions))


def estimate_tree(tree: SearchTree, config: EstimateConfig = EstimateConfig()) -> TreeEstimate:
    raw_values = tuple(node.value for node in tree.nodes)

    @cache
    def estimate(node_id):
        node = tree.nodes[node_id]
        children = {child: estimate(child) for edge in node.edges for child in edge.children()}
        return _estimate_node(node, children, raw_values, config)

    return TreeEstimate(tuple(estimate(node.id) for node in tree.nodes))


def forecast_root_values(tree: SearchTree, config: EstimateConfig, base: TreeEstimate, step: Step,
                         signals: Sequence[float], *, exact: bool = False) -> tuple[float, ...]:
    """Back up a set of mutually exclusive outcomes through the same affected sub-DAG."""
    model = config.observation_model
    raw_values = tuple(node.value for node in tree.nodes)
    affected = set(tree.ancestors(step.node_id))

    @cache
    def forecast(node_id):
        if node_id not in affected:
            return (base.nodes[node_id].value,) * len(signals)
        node = tree.nodes[node_id]
        anchors = action_anchors(node, config)
        variance = model.action_sd(node.value, anchors)**2
        # Each evidence row is (raw values, backed values, observation variance). Except
        # for the probed edge, only the backed values can change across outcomes.
        evidence = []
        for i, edge in enumerate(node.edges):
            if node_id == step.node_id and i == step.edge_idx:
                if step.kind == 'sample':
                    samples = tuple(edge.samples.values())
                    count = len(samples) + 1
                    raw = tuple(s.value for s in samples)
                    backed = tuple(forecast(s.child) if s.child is not None else (s.value,) * len(signals)
                                   for s in samples)
                    initial = tuple(fsum((*raw, v)) / count for v in signals)
                    continuation = tuple(fsum((*values, v)) / count
                                         for values, v in zip(zip(*backed), signals)) if backed else signals
                    noise = sample_variance(model, count, sum(not s.exact for s in samples) + (not exact))
                else:
                    initial = continuation = signals
                    noise = 0. if exact else model.nn_sd**2
            else:
                if edge.samples:
                    samples = tuple(edge.samples.values())
                    count = len(samples)
                    initial = (fsum(s.value for s in samples) / count,) * len(signals)
                    backed = [forecast(s.child) if s.child is not None else (s.value,) * len(signals) for s in samples]
                    continuation = tuple(fsum(values) / count for values in zip(*backed))
                    noise = sample_variance(model, count, sum(not s.exact for s in samples))
                elif edge.child is not None:
                    initial = (raw_values[edge.child],) * len(signals)
                    continuation = forecast(edge.child)
                    noise = model.nn_sd**2
                elif edge.outcome_value is not None:
                    initial = continuation = (edge.outcome_value,) * len(signals)
                    noise = 0. if edge.exact else model.nn_sd**2
                else:
                    evidence.append(None)
                    continue
            precision = 1 / (variance + noise)
            evidence.append((initial, continuation, precision, variance / (variance + noise)))
        observed = tuple((anchor, row) for anchor, row in zip(anchors, evidence) if row is not None)
        precision = 1 / model.shared_sd**2 + fsum(row[2] for _, row in observed)
        shared = tuple(fsum((row[0][i] - anchor) * row[2] for anchor, row in observed) / precision
                       for i in range(len(signals)))
        return tuple(max((unresolved_prior(anchor + error) if row is None else
                          probability((1 - row[3]) * (anchor + error) + row[3] * row[1][i])
                          for anchor, row in zip(anchors, evidence)), default=node.value)
                     for i, error in enumerate(shared))

    return forecast(0)
