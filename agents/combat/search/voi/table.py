"""Kalman belief and recomputed DAG candidate decision table."""
from dataclasses import dataclass
from functools import partial
from math import sqrt

import numpy as np

from .scorer import DEFAULT_SCORER, RowScorer, STRESS_MULTIPLIER
from .tree import (
    Choice, DEFAULT_MAX_WORLDS, SearchTree, envelope_gain,
    root_flip_probability, root_voi, root_voi_from_envelopes, softmax,
)

DEFAULT_PRIOR_SCALE = .03
DEFAULT_INITIAL_SD_CAP = .06
DEFAULT_GAP_SD_FLOOR_RATIO = .25
DEFAULT_SHORTLIST = 4
DEFAULT_PROBE_SD = .08
DEFAULT_STATE_CORRELATION = .75


@dataclass(frozen=True)
class Measurement:
    name: str
    h: np.ndarray
    noise_var: float
    cost: int = 1


def prior_action_sd(value, sd_cap, floor_ratio=DEFAULT_GAP_SD_FLOOR_RATIO):
    """Stationary immediate action SD: Bernoulli scaling with a nonterminal epistemic gap-SD floor."""
    cap = max(0., float(sd_cap))
    if cap == 0.:
        return 0.
    v = min(1., max(0., float(value)))
    bern_sd = 2. * cap * sqrt(v * (1. - v))
    floor_sd = max(0., float(floor_ratio)) * cap
    return min(.5, max(floor_sd, bern_sd))


def node_priors(value, full_logits, shortlist, prior_scale, sd_cap):
    """Select top-K actions from full logits, preserving full policy probabilities and excluded mass."""
    l_full = np.asarray(full_logits, dtype=float)
    if not len(l_full):
        return (np.array([], dtype=int), np.array([], dtype=float),
                np.array([], dtype=float), np.array([], dtype=float), 0., 0.)
    pi_full = softmax(l_full)
    order = np.argsort(-l_full, kind='stable')[:int(shortlist)]
    short_logits = l_full[order]
    short_pi = pi_full[order]
    excluded_mass = max(0., 1. - float(short_pi.sum()))
    advantages = float(prior_scale) * (short_logits - float(short_logits[0]))
    sd = prior_action_sd(value, sd_cap)
    return order, short_pi, short_logits, advantages, sd, excluded_mass


def decompose_child_variance(parent_var, target_var, state_correlation=DEFAULT_STATE_CORRELATION):
    """Split child variance into shared parent state scaling gamma and independent local variance.

    Defines x_{c,b} = mu_p + adv_b + gamma * (x_p - mu_p) + eta_{c,b} with Var(eta) = local_var >= 0,
    guaranteeing Var(x_{c,b}) == target_var at every tree depth and sibling correlation == state_correlation.
    """
    vp = max(0., float(parent_var))
    vt = max(0., float(target_var))
    corr = min(1., max(0., float(state_correlation)))
    if vt <= 0. or vp <= 1e-15:
        return 0., vt
    shared_var = corr * vt
    gamma = sqrt(shared_var / vp)
    local_var = max(0., vt - shared_var)
    return gamma, local_var


def chance_sample_variance(prior_mean, world_values, probe_sd):
    """Estimate single-world outcome variance from prior anchor and observed world outcomes."""
    pts = [float(prior_mean), *(float(v) for v in world_values)]
    avg = sum(pts) / len(pts)
    scatter = sum((x - avg)**2 for x in pts)
    return (float(probe_sd)**2 + scatter) / len(pts)


class Belief:
    """Linear-Gaussian Kalman belief (with optional scale-mixture surprise regimes)."""
    def __init__(self, means, cov, scales=(1.,), probabilities=(1.,)):
        self.mean = np.array(means, dtype=float)
        self.cov = np.array(cov, dtype=float)
        self.scales = np.array(scales, dtype=float)
        self.log_weights = np.log(np.array(probabilities, dtype=float))
        if (self.scales.shape != self.log_weights.shape or min(self.scales) <= 0 or
                not np.isfinite(self.log_weights).all() or not np.isclose(sum(probabilities), 1)):
            raise ValueError('invalid scale mixture')

    def clone(self):
        b = object.__new__(Belief)
        b.mean = self.mean.copy()
        b.cov = self.cov.copy()
        b.scales = self.scales.copy()
        b.log_weights = self.log_weights.copy()
        return b

    def spawn_bounded_child(self, base_index, delta_mean, target_var, state_correlation=DEFAULT_STATE_CORRELATION):
        """Append child leaf with exact marginal variance target_var (never growing with depth)."""
        gamma, local_var = decompose_child_variance(self.cov[base_index, base_index], target_var, state_correlation)
        idx = len(self.mean)
        self.mean = np.append(self.mean, self.mean[base_index] + float(delta_mean))
        n = len(self.mean)
        expanded = np.zeros((n, n), dtype=float)
        expanded[:idx, :idx] = self.cov
        col = gamma * self.cov[:, base_index]
        expanded[:idx, idx] = col
        expanded[idx, :idx] = col
        expanded[idx, idx] = gamma**2 * self.cov[base_index, base_index] + local_var
        self.cov = expanded
        return idx

    def prediction(self, m):
        h = m.h if len(m.h) == len(self.mean) else np.pad(m.h, (0, len(self.mean) - len(m.h)))
        ph = self.cov @ h
        sd = sqrt(max(0., float(h @ ph) + m.noise_var))
        return float(h @ self.mean), sd, (ph / sd if sd > 0 else np.zeros_like(ph))

    def observe(self, m, y):
        center, sd, shift = self.prediction(m)
        if sd <= 0:
            return
        z = (y - center) / sd
        self.mean += shift * z
        self.cov -= np.outer(shift, shift)
        self.log_weights -= np.log(self.scales) + .5 * (z / self.scales)**2
        self.log_weights -= np.logaddexp.reduce(self.log_weights)

    def shifts_gain(self, shift, target):
        if isinstance(target, SearchTree):
            return [target.dag_root_voi(self.mean, shift * s) for s in self.scales]
        if isinstance(target, Choice):
            return [root_voi(target, self.mean, shift * s) for s in self.scales]
        intercepts, slopes = target @ self.mean, target @ shift
        return [envelope_gain(intercepts, slopes * s) for s in self.scales]

    def gain_by_scale(self, m, target):
        _, _, shift = self.prediction(m)
        return self.shifts_gain(shift, target)

    def voi(self, m, target):
        return sum(float(w) * g for w, g in zip(np.exp(self.log_weights), self.gain_by_scale(m, target)))


adaptive_belief = partial(Belief, scales=(1., 3.), probabilities=(.9, .1))


def buy(rows):
    """Select top-scoring affordable frontier step beating Score(STOP) == 0."""
    return next((r['id'] for r in rows if r['affordable'] and r['score'] > 0), None)


class DecisionTable:
    """Recomputes DAG frontier steps on every evaluation and scores rows via RowScorer."""
    def __init__(self, root, *, belief_factory=Belief, prior_scale=DEFAULT_PRIOR_SCALE,
                 initial_sd_cap=DEFAULT_INITIAL_SD_CAP, shortlist=DEFAULT_SHORTLIST,
                 probe_sd=DEFAULT_PROBE_SD, max_worlds=DEFAULT_MAX_WORLDS, max_depth=8,
                 thinking_override=None, scorer: RowScorer = DEFAULT_SCORER,
                 state_key=None, sim_ref=None):
        if shortlist < 1 or not np.isfinite(probe_sd) or probe_sd <= 0:
            raise ValueError('invalid shortlist or probe SD')
        self.shortlist, self.probe_sd = int(shortlist), float(probe_sd)
        self.prior_scale, self.initial_sd_cap = float(prior_scale), float(initial_sd_cap)
        self.max_worlds = int(max_worlds)
        self.scorer = DEFAULT_SCORER if scorer is None else scorer

        logits = np.array(root['logits'], dtype=float)
        self.root_value = float(root['value'])
        raw_thinking = root.get('thinking') or ()
        if thinking_override is not None:
            g = float(thinking_override)
            self.thinking = (.35 * g, .75 * g, .95 * g, g) if g > 0 else ()
        else:
            self.thinking = tuple(float(x) for x in raw_thinking)
        self.thinking_override = thinking_override

        self.actions, pi_root, short_logits, adv_root, self.prior_sd, excluded_root = node_priors(
            self.root_value, logits, self.shortlist, self.prior_scale, self.initial_sd_cap)
        action_means = self.root_value + adv_root

        k = len(action_means)
        self.world_offset = k
        means = np.concatenate([action_means, np.zeros(self.max_worlds)])
        variances = [self.prior_sd**2] * k + [self.probe_sd**2] * self.max_worlds
        self.belief = belief_factory(means, np.diag(variances))

        labels = root.get('actions') or [str(int(a)) for a in self.actions]
        short_labels = [labels[int(a)] for a in self.actions] if len(labels) == len(logits) else list(labels)[:k]
        root_key = state_key if state_key is not None else root.get('key')
        self.tree = SearchTree(
            root.get('turn', 0), self.actions, short_labels, self.root_value,
            pi_root, short_logits, self.thinking, self.prior_sd, range(k),
            excluded_mass=excluded_root, state_key=root_key, sim_ref=sim_ref,
            max_worlds=self.max_worlds, max_depth=max_depth,
        )

    def clone(self, *, scorer=None):
        """Deep-copy belief and DAG state for counterfactual row forking."""
        d = object.__new__(DecisionTable)
        d.shortlist, d.probe_sd = self.shortlist, self.probe_sd
        d.prior_scale, d.initial_sd_cap = self.prior_scale, self.initial_sd_cap
        d.max_worlds = self.max_worlds
        d.scorer = self.scorer if scorer is None else scorer
        d.actions = self.actions.copy()
        d.root_value = self.root_value
        d.thinking = self.thinking
        d.thinking_override = self.thinking_override
        d.prior_sd = self.prior_sd
        d.world_offset = self.world_offset
        d.belief = self.belief.clone()

        t = object.__new__(SearchTree)
        t.max_worlds, t.max_depth = self.tree.max_worlds, self.tree.max_depth
        t.by_key = dict(self.tree.by_key)
        from .tree import Edge, Node
        t.nodes = [
            Node(
                n.id, set(n.parents), n.depth, n.turn, n.world, n.state_key, n.label,
                n.value, n.prior_sd, n.prior.copy(), n.logits.copy(), n.thinking,
                [Edge(e.action_idx, e.label, e.prior, e.logit_gap, e.leaf, e.chance, e.terminal,
                      dict(e.worlds), dict(e.world_leaves), dict(e.world_values))
                 for e in n.edges],
                n.spent, n.sim_ref, n.excluded_mass, n.innovation,
            )
            for n in self.tree.nodes
        ]
        d.tree = t
        return d

    def measurement_for(self, step, *, terminal=False, chance=None):
        h = np.zeros(len(self.belief.mean))
        h[step.leaf] = 1.
        node = self.tree.nodes[step.node_id]
        edge = node.edges[step.edge_idx]
        is_chance = edge.chance if chance is None else bool(chance)
        bound = step.world >= 0 and node.world < 0 and is_chance
        if bound:
            h[self.world_offset + step.world] = 1.
        noise = 0. if (terminal and not bound) else .5 * self.probe_sd**2
        return Measurement(step.key, h, noise, cost=1)

    def step_prediction(self, step):
        if step.kind == 'sample':
            edge = self.tree.nodes[step.node_id].edges[step.edge_idx]
            n, c = len(edge.worlds), self.max_worlds
            prior_mean = float(self.belief.mean[step.leaf])
            adj = [v - float(self.belief.mean[self.world_offset + w])
                   for w, v in edge.world_values.items()]
            noise_var = chance_sample_variance(prior_mean, adj, self.probe_sd)
            bw_idx = self.world_offset + step.world
            bw_mean = float(self.belief.mean[bw_idx])
            bw_var = float(self.belief.cov[bw_idx, bw_idx])
            center = ((c - n) * prior_mean + sum(adj)) / c + bw_mean
            base_sd = sqrt(max(0., noise_var + bw_var))
            shift = np.zeros(len(self.belief.mean))
            shift[step.leaf] = base_sd / max(1, c - n)
            return center, base_sd, shift, noise_var
        m = self.measurement_for(step)
        center, base_sd, shift = self.belief.prediction(m)
        return center, base_sd, shift, m.noise_var

    def candidates(self, price, remaining):
        if len(self.actions) <= 1:
            return []
        weights = np.exp(self.belief.log_weights)
        scale_factor = float(np.sqrt(weights @ self.belief.scales**2))
        affordable = 1 <= remaining
        base_rows = []
        for step in self.tree.frontier():
            center, base_sd, shift, noise_var = self.step_prediction(step)
            envelopes_by_scale = [
                self.tree.root_envelopes(self.belief.mean, shift * s)
                for s in self.belief.scales
            ]
            gains = [root_voi_from_envelopes(envs) for envs in envelopes_by_scale]
            voi_1 = float(weights @ gains)
            flip_prob_1 = float(weights @ [root_flip_probability(envs) for envs in envelopes_by_scale])
            voi_stress = float(weights @ self.belief.shifts_gain(STRESS_MULTIPLIER * shift, self.tree))
            base_rows.append(dict(
                id=step.key, kind=step.kind, node_id=step.node_id, edge_idx=step.edge_idx,
                action_idx=step.action_idx, world=step.world, depth=step.depth,
                label=step.path, predicted=center, base_sd=base_sd,
                predictive_sd=base_sd * scale_factor, noise_var=noise_var,
                shift=shift[:len(self.actions)].tolist(), gains=gains,
                voi_1=voi_1, voi_stress=voi_stress, flip_prob_1=flip_prob_1,
                cost=1, affordable=affordable,
            ))
        return self.scorer.score_rows(self.tree, self.belief.mean, base_rows, remaining, price)

    def step_by_key(self, key):
        return next(s for s in self.tree.frontier() if s.key == key)

    def root_values(self):
        return self.tree.root_values(self.belief.mean)

    def realized_gain(self):
        return self.tree.realized_gain(0, self.belief.mean)

    def select(self, price, remaining):
        if remaining < 1:
            return None
        key = buy(self.candidates(price, remaining))
        return None if key is None else self.step_by_key(key)

    def observe_step(self, step, *, value, chance, turn=0, actions=(), logits=(),
                     thinking=(), state_key=None, sim_ref=None, terminal=False):
        self.tree.add_spend(step.node_id, 1)
        parent = self.tree.nodes[step.node_id]
        edge = parent.edges[step.edge_idx]
        is_chance_edge = bool(chance and parent.world < 0)
        predicted = self.step_prediction(step)[0]
        innovation = float(value) - predicted

        existing_id, is_cycle = self.tree.find_transposition(step.node_id, chance, step.world, state_key)
        has_children = not terminal and not is_cycle and len(logits) > 0
        if has_children and existing_id is None:
            order, pi_c, short_logits, adv_c, sd_child, excluded_c = node_priors(
                value, logits, self.shortlist, self.prior_scale, self.initial_sd_cap)
            short_labels = [actions[int(i)] for i in order]
        else:
            sd_child, excluded_c = 0., 0.

        if is_chance_edge:
            if step.world >= 0:
                prior_mean = float(self.belief.mean[step.leaf])
                adj = [v - float(self.belief.mean[self.world_offset + w])
                       for w, v in edge.world_values.items()]
                w_noise = (float(self.belief.cov[step.leaf, step.leaf])
                           + chance_sample_variance(prior_mean, adj, self.probe_sd))
                h_w = np.zeros(len(self.belief.mean))
                h_w[self.world_offset + step.world] = 1.
                self.belief.observe(Measurement(step.key, h_w, w_noise), float(value) - prior_mean)
            if existing_id is not None and not is_cycle:
                self.tree.link_existing(step, chance, value, existing_id)
                return float(value), predicted
            if not has_children:
                term_leaf = self.belief.spawn_bounded_child(
                    step.leaf, float(value) - self.belief.mean[step.leaf], 0.)
                self.tree.add_child(step, chance, turn, value, 0., terminal=True, terminal_leaf=term_leaf)
                return float(value), predicted
            w_base = self.belief.spawn_bounded_child(
                step.leaf, float(value) - self.belief.mean[step.leaf], sd_child**2, DEFAULT_STATE_CORRELATION)
            child_leaves = [
                self.belief.spawn_bounded_child(w_base, dm, sd_child**2, DEFAULT_STATE_CORRELATION)
                for dm in adv_c
            ]
        else:
            m = self.measurement_for(step, terminal=terminal, chance=bool(chance))
            self.belief.observe(m, float(value))
            if existing_id is not None and not is_cycle:
                self.tree.link_existing(step, chance, value, existing_id)
                return float(value), predicted
            if not has_children:
                self.belief.mean[step.leaf] = float(value)
                self.tree.add_child(step, chance, turn, value, 0., terminal=True)
                return float(value), predicted
            child_leaves = [
                self.belief.spawn_bounded_child(step.leaf, dm, sd_child**2, DEFAULT_STATE_CORRELATION)
                for dm in adv_c
            ]

        self.tree.add_child(
            step, chance, turn, value, sd_child, order, short_labels,
            pi_c, short_logits, thinking, child_leaves,
            excluded_mass=excluded_c, innovation=innovation,
            state_key=state_key, sim_ref=sim_ref,
        )
        return float(value), predicted

    def best_move(self):
        return int(self.actions[int(self.root_values().argmax())])
