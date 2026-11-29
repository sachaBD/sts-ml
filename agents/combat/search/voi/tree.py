"""Recursive search DAG (Choice / Chance / Leaf) and memoized 1D upper-envelope VOI."""
from dataclasses import dataclass, field
from math import erfc, exp, inf, isfinite, pi, sqrt
from typing import Any

import numpy as np

DEFAULT_MAX_WORLDS = 8


@dataclass(frozen=True)
class Step:
    node_id: int
    edge_idx: int
    action_idx: int
    world: int
    leaf: int
    depth: int
    kind: str  # 'expand' or 'sample'
    path: str

    @property
    def key(self):
        return f'{self.node_id}:{self.edge_idx}:{self.world}'


@dataclass(frozen=True)
class WorldSample:
    value: float
    child: int | None = None
    terminal_leaf: int | None = None
    exact: bool = False


@dataclass
class Edge:
    action_idx: int
    label: str
    prior: float
    logit_gap: float
    leaf: int
    terminal: bool = False
    child: int | None = None
    samples: dict[int, WorldSample] = field(default_factory=dict)
    # Leaf outcomes not represented by a child node (terminal or bootstrap cutoff).
    outcome_value: float | None = None
    exact: bool = False
    sampled_in_bound_world: bool = False

    @property
    def chance(self):
        return bool(self.samples)

    @property
    def outcome_count(self):
        return len(self.samples) if self.chance else int(self.child is not None)

    def children(self):
        if self.child is not None:
            yield self.child
        for sample in self.samples.values():
            if sample.child is not None:
                yield sample.child


@dataclass
class Node:
    id: int
    parents: set
    depth: int
    turn: int
    world: int  # -1 = public state, >= 0 = particle world
    state_key: Any
    label: str
    value: float
    prior_sd: float
    prior: np.ndarray
    logits: np.ndarray
    thinking: tuple
    edges: list
    spent: int = 0
    sim_ref: Any = None
    excluded_mass: float = 0.
    innovation: float = 0.


def softmax(logits):
    arr = np.asarray(logits, dtype=float)
    if not len(arr):
        return arr
    w = np.exp(arr - arr.max())
    return w / w.sum()


def _normal_cdf(x):
    if x == -inf:
        return 0.
    if x == inf:
        return 1.
    return .5 * erfc(-float(x) / sqrt(2.))


def _normal_loss(t):
    return exp(-.5 * t * t) / sqrt(2. * pi) - t * erfc(t / sqrt(2.)) / 2.


def upper_hull(lines):
    hull = []
    for m, b in sorted((float(m), float(b)) for m, b in lines):
        cross = -inf
        while hull:
            start, old_m, old_b = hull[-1]
            if m != old_m:
                cross = (old_b - b) / (m - old_m)
                if cross > start:
                    break
            hull.pop()
            cross = -inf
        hull.append((cross, m, b))
    return hull


def _combine_chance_hulls(weights, hulls):
    cuts = sorted({x for h in hulls for x, _, _ in h if x > -inf})
    idx = [0] * len(hulls)
    lines = []
    for x in [-inf, *cuts]:
        for j, h in enumerate(hulls):
            while idx[j] + 1 < len(h) and h[idx[j] + 1][0] <= x:
                idx[j] += 1
        m = sum(w * h[i][1] for w, h, i in zip(weights, hulls, idx))
        b = sum(w * h[i][2] for w, h, i in zip(weights, hulls, idx))
        lines.append((m, b))
    return upper_hull(lines)


def envelope_at(hull, z=0.):
    return max(b + m * z for _, m, b in hull)


def envelope_mean(hull):
    gain = sum((m - prev) * _normal_loss(abs(float(x)))
               for (_, prev, _), (x, m, _) in zip(hull, hull[1:]))
    return float(envelope_at(hull, 0.) + gain)


def root_voi_from_envelopes(envelopes):
    if len(envelopes) <= 1:
        return 0.
    joint = upper_hull((m, b) for env in envelopes for _, m, b in env)
    return max(0., float(envelope_mean(joint) - max(envelope_mean(env) for env in envelopes)))


def root_flip_probability(envelopes):
    """Probability under Z ~ N(0, 1) that a challenger envelope strictly exceeds the z=0 incumbent."""
    if len(envelopes) <= 1:
        return 0.
    r_star = int(np.argmax([envelope_at(env, 0.) for env in envelopes]))
    inc = envelopes[r_star]
    chal = upper_hull((m, b) for r, env in enumerate(envelopes) if r != r_star for _, m, b in env)
    cuts = sorted({x for h in (inc, chal) for x, _, _ in h if isfinite(x)})
    bounds = [-inf, *cuts, inf]
    i_idx = c_idx = 0
    prob = 0.
    for lo, hi in zip(bounds, bounds[1:]):
        while i_idx + 1 < len(inc) and inc[i_idx + 1][0] <= lo:
            i_idx += 1
        while c_idx + 1 < len(chal) and chal[c_idx + 1][0] <= lo:
            c_idx += 1
        _, m_i, b_i = inc[i_idx]
        _, m_c, b_c = chal[c_idx]
        dm, db = m_c - m_i, b_c - b_i
        if abs(dm) <= 1e-15:
            a, b = (lo, hi) if db > 1e-12 else (hi, lo)
        elif dm > 0:
            a, b = max(lo, -db / dm), hi
        else:
            a, b = lo, min(hi, -db / dm)
        if a < b:
            prob += _normal_cdf(b) - _normal_cdf(a)
    return min(1., max(0., float(prob)))


def chance_weights(num_sampled, max_worlds=DEFAULT_MAX_WORLDS):
    """Return (prior_weight, per_world_weight) for n sampled worlds out of capacity c = max_worlds."""
    n = int(num_sampled)
    if n <= 0:
        return 1., 0.
    c = max(1, int(max_worlds))
    if n >= c:
        return 0., 1. / n
    return (c - n) / c, 1. / c


class SearchTree:
    """Uniform multi-step decision DAG storing (prior, value, thinking) at every node."""
    def __init__(self, root_turn, action_indices, labels, value, prior, logits, thinking,
                 prior_sd, leaves, *, excluded_mass=0., state_key=None, sim_ref=None,
                 max_worlds=DEFAULT_MAX_WORLDS, max_depth=8):
        self.max_worlds, self.max_depth = int(max_worlds), int(max_depth)
        prior_arr = np.asarray(prior, dtype=float)
        logits_arr = np.asarray(logits, dtype=float)
        top = float(logits_arr[0]) if len(logits_arr) else 0.
        edges = [Edge(int(ai), str(lbl), float(pr), float(lg - top), int(lf))
                 for ai, lbl, pr, lg, lf in zip(action_indices, labels, prior_arr, logits_arr, leaves)]
        self.nodes = [Node(0, set(), 0, int(root_turn), -1, state_key, 'Root', float(value),
                           float(prior_sd), prior_arr, logits_arr,
                           tuple(float(x) for x in thinking), edges, 0, sim_ref,
                           float(excluded_mass), 0.)]
        self.by_key = {(state_key, -1): 0} if state_key is not None else {}

    def add_spend(self, node_id, amount=1):
        for aid in self.ancestors(node_id):
            self.nodes[aid].spent += amount

    def ancestors(self, node_id):
        """Return sorted tuple of distinct DAG ancestor node IDs (including node_id itself)."""
        stack = [int(node_id)]
        seen = set()
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            stack.extend(self.nodes[cur].parents)
        return tuple(sorted(seen))

    def root_reach(self, node_id, edge_idx=None):
        """Return tuple of root edge indices (0..K-1) that can reach (node_id, edge_idx) in the DAG."""
        if int(node_id) == 0 and edge_idx is not None:
            return (int(edge_idx),)
        anc = set(self.ancestors(node_id))
        return tuple(
            r for r, e in enumerate(self.nodes[0].edges)
            if any(cid in anc for cid in e.children())
        )

    def _reaches(self, start_id, target_id):
        stack = [int(start_id)]
        seen = set()
        while stack:
            cur = stack.pop()
            if cur == target_id:
                return True
            if cur in seen:
                continue
            seen.add(cur)
            for e in self.nodes[cur].edges:
                stack.extend(e.children())
        return False

    def find_transposition(self, parent_id, chance, world, state_key):
        if state_key is None:
            return None, False
        parent = self.nodes[parent_id]
        child_world = int(world) if (chance or parent.world >= 0) else -1
        cid = self.by_key.get((state_key, child_world))
        if cid is None:
            return None, False
        return cid, self._reaches(cid, parent_id)

    def _record_outcome(self, step, chance, value, *, child=None, terminal_leaf=None, exact=False):
        parent = self.nodes[step.node_id]
        edge = parent.edges[step.edge_idx]
        if chance and parent.world < 0:
            edge.samples[step.world] = WorldSample(float(value), child, terminal_leaf, exact)
        else:
            edge.child = child
            edge.terminal = child is None
            edge.outcome_value = float(value) if edge.terminal else None
            edge.exact = exact
            edge.sampled_in_bound_world = bool(chance)

    def link_existing(self, step, chance, value, target_id):
        self._record_outcome(step, chance, value, child=int(target_id))
        self.nodes[target_id].parents.add(step.node_id)

    def add_child(self, step, chance, turn, value, prior_sd, action_indices=(), child_labels=(),
                  child_prior=(), child_logits=(), thinking=(), child_leaves=(),
                  *, excluded_mass=0., innovation=0., state_key=None, sim_ref=None,
                  terminal=False, terminal_leaf=None):
        parent = self.nodes[step.node_id]
        if terminal or not len(child_labels):
            if terminal_leaf is None:
                terminal_leaf = step.leaf
            self._record_outcome(step, chance, value, terminal_leaf=int(terminal_leaf), exact=terminal)
            return None
        cid = len(self.nodes)
        prior_arr = np.asarray(child_prior, dtype=float)
        logits_arr = np.asarray(child_logits, dtype=float)
        top = float(logits_arr[0])
        edges = [Edge(int(ai), str(lbl), float(pr), float(lg - top), int(lf))
                 for ai, lbl, pr, lg, lf in zip(action_indices, child_labels, prior_arr, logits_arr, child_leaves)]
        child_world = int(step.world) if (chance or parent.world >= 0) else -1
        self.nodes.append(Node(
            cid, {parent.id}, parent.depth + 1, int(turn), child_world, state_key,
            str(step.path), float(value), float(prior_sd), prior_arr, logits_arr,
            tuple(float(x) for x in thinking), edges, 0, sim_ref,
            float(excluded_mass), float(innovation),
        ))
        self._record_outcome(step, chance, value, child=cid)
        if state_key is not None:
            self.by_key[(state_key, child_world)] = cid
        return cid

    def _leaf_hull(self, leaf_idx, means, shifts):
        return [(-inf, float(shifts[leaf_idx]), float(means[leaf_idx]))]

    def edge_hull(self, edge, means, shifts, memo=None):
        if memo is None:
            memo = {}
        if edge.child is not None:
            return self.node_hull(edge.child, means, shifts, memo)
        if not edge.samples:
            return self._leaf_hull(edge.leaf, means, shifts)
        prior_w, world_w = chance_weights(len(edge.samples), self.max_worlds)
        weights, hulls = [], []
        if prior_w > 0:
            weights.append(prior_w)
            hulls.append(self._leaf_hull(edge.leaf, means, shifts))
        for sample in edge.samples.values():
            weights.append(world_w)
            hulls.append(
                self._leaf_hull(sample.terminal_leaf, means, shifts)
                if sample.child is None else self.node_hull(sample.child, means, shifts, memo)
            )
        return hulls[0] if len(hulls) == 1 else _combine_chance_hulls(weights, hulls)

    def node_hull(self, node_id, means, shifts, memo=None):
        if memo is None:
            memo = {}
        nid = int(node_id)
        cached = memo.get(nid)
        if cached is not None:
            return cached
        node = self.nodes[nid]
        hull = upper_hull((m, b) for e in node.edges for _, m, b in self.edge_hull(e, means, shifts, memo))
        memo[nid] = hull
        return hull

    def root_envelopes(self, means, shifts):
        memo = {}
        return [self.edge_hull(e, means, shifts, memo) for e in self.nodes[0].edges]

    def edge_value(self, edge, means, memo=None):
        zeros = np.zeros(len(means))
        return float(envelope_at(self.edge_hull(edge, means, zeros, memo), 0.))

    def realized_gain(self, node_id, means, memo=None):
        node = self.nodes[node_id]
        if not node.edges:
            return 0.
        if memo is None:
            memo = {}
        qs = [self.edge_value(e, means, memo) for e in node.edges]
        return max(0., float(max(qs) - qs[0]))

    def root_values(self, means):
        memo = {}
        return np.array([self.edge_value(e, means, memo) for e in self.nodes[0].edges])

    def frontier(self):
        steps = []
        self._collect_frontier(self.nodes[0], '', steps, set())
        return steps

    def _collect_frontier(self, node, prefix, out, visited):
        if node.id in visited or node.depth >= self.max_depth:
            return
        visited.add(node.id)
        for i, edge in enumerate(node.edges):
            if edge.terminal:
                continue
            path = f'{prefix} → {edge.label}' if prefix else edge.label
            if not edge.outcome_count:
                w = 0 if node.world < 0 else node.world
                out.append(Step(node.id, i, edge.action_idx, w, edge.leaf,
                                node.depth + 1, 'expand', path))
                continue
            if edge.child is not None:
                self._collect_frontier(self.nodes[edge.child], path, out, visited)
                continue
            if len(edge.samples) < self.max_worlds:
                next_w = len(edge.samples)
                out.append(Step(node.id, i, edge.action_idx, next_w, edge.leaf,
                                node.depth + 1, 'sample', f'{path} [W{next_w+1}]'))
            for w, sample in edge.samples.items():
                if sample.child is not None:
                    self._collect_frontier(self.nodes[sample.child], f'{path} [W{w+1}]', out, visited)

    def serialize(self, means, sds):
        rendered = set()
        memo = {}

        def build(node):
            shared = node.id in rendered
            rendered.add(node.id)
            qs = [self.edge_value(e, means, memo) for e in node.edges]
            best_i = int(np.argmax(qs)) if qs else -1
            edges = []
            if not shared:
                for i, (e, q) in enumerate(zip(node.edges, qs)):
                    children = [build(self.nodes[cid]) for cid in e.children()]
                    edges.append(dict(
                        label=e.label, prior=e.prior, q=q, leaf_mean=float(means[e.leaf]),
                        sd=float(sds[e.leaf]), best=(i == best_i), chance=e.chance,
                        terminal=e.terminal, worlds=e.outcome_count, max_worlds=self.max_worlds,
                        children=children,
                    ))
            return dict(id=node.id, depth=node.depth, turn=node.turn, world=node.world,
                        label=node.label, value=node.value, prior_sd=node.prior_sd,
                        excluded_mass=node.excluded_mass, innovation=node.innovation,
                        thinking=list(node.thinking), spent=node.spent,
                        shared=shared, parents=len(node.parents), edges=edges)

        return build(self.nodes[0])
