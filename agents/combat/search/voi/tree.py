"""Recursive search DAG (Choice / Chance / Leaf) and memoized 1D upper-envelope VOI."""
from dataclasses import dataclass, field
from itertools import product
from math import erfc, exp, inf, isfinite, pi, sqrt
from typing import Any

import numpy as np

DEFAULT_MAX_WORLDS = 8


@dataclass(frozen=True)
class Leaf:
    index: int


@dataclass(frozen=True)
class Choice:
    actions: dict


@dataclass(frozen=True)
class Chance:
    outcomes: dict  # label -> (probability, child)


def policies(node, size):
    """Enumerate feasible contingent plans (used to verify envelope propagation)."""
    if isinstance(node, Leaf):
        reach = np.zeros(size)
        reach[node.index] = 1.
        yield {}, reach
    elif isinstance(node, Choice):
        for action, child in node.actions.items():
            for plan, reach in policies(child, size):
                yield {action: plan}, reach
    elif isinstance(node, Chance):
        labels = list(node.outcomes)
        weights, children = zip(*node.outcomes.values())
        if min(weights) < 0 or not np.isclose(sum(weights), 1):
            raise ValueError('invalid chance probabilities')
        for combination in product(*(policies(c, size) for c in children)):
            plans, reaches = zip(*combination)
            yield dict(zip(labels, plans)), weights @ np.stack(reaches)
    else:
        raise TypeError(f'unknown tree node: {node!r}')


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


@dataclass
class Edge:
    action_idx: int
    label: str
    prior: float
    logit_gap: float
    leaf: int
    chance: bool = False
    terminal: bool = False
    worlds: dict = field(default_factory=dict)        # world_id -> child node_id | None
    world_leaves: dict = field(default_factory=dict)  # world_id -> leaf index for terminal worlds
    world_values: dict = field(default_factory=dict)  # world_id -> observed scalar value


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


def envelope_gain(intercepts, slopes):
    hull = upper_hull(zip(slopes, intercepts))
    return max(0., float(envelope_mean(hull) - envelope_at(hull, 0.)))


def node_envelope(node, means, shifts):
    if isinstance(node, Leaf):
        return [(-inf, float(shifts[node.index]), float(means[node.index]))]
    if isinstance(node, Choice):
        return upper_hull((m, b) for child in node.actions.values()
                          for _, m, b in node_envelope(child, means, shifts))
    if isinstance(node, Chance):
        weights, children = zip(*node.outcomes.values())
        if min(weights) < 0 or not np.isclose(sum(weights), 1):
            raise ValueError('invalid chance probabilities')
        hulls = [node_envelope(c, means, shifts) for c in children]
        return _combine_chance_hulls(weights, hulls)
    raise TypeError(f'unknown tree node: {node!r}')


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


def root_voi(root, means, shifts):
    """Expected improvement in today's root choice: E[max_a Q_a(Z)] - max_a E[Q_a(Z)]."""
    if not isinstance(root, Choice) or len(root.actions) <= 1:
        return 0.
    envelopes = [node_envelope(child, means, shifts) for child in root.actions.values()]
    return root_voi_from_envelopes(envelopes)


def chance_weights(num_sampled, max_worlds=DEFAULT_MAX_WORLDS):
    """Return (prior_weight, per_world_weight) for n sampled worlds out of capacity c = max_worlds."""
    n = int(num_sampled)
    if n <= 0:
        return 1., 0.
    c = max(1, int(max_worlds))
    if n >= c:
        return 0., 1. / n
    return (c - n) / c, 1. / c


def chance_outcomes(sampled, prior_leaf, max_worlds=DEFAULT_MAX_WORLDS):
    """Shrink sampled Chance world outcomes toward prior_leaf until max_worlds samples are observed.

    With n sampled worlds and capacity c = max_worlds:
    - n == 0: 100% prior_leaf
    - 1 <= n < c: (c - n) / c on prior_leaf and 1 / c on each sampled world
    - n >= c: 1 / n on each sampled world (100% children average, 0% prior)
    """
    n = len(sampled)
    if n == 0:
        return prior_leaf
    prior_w, world_w = chance_weights(n, max_worlds)
    if prior_w == 0.:
        outcomes = {k: (world_w, child) for k, child in sampled.items()}
        return next(iter(outcomes.values()))[1] if n == 1 else Chance(outcomes)
    outcomes = {'prior': (prior_w, prior_leaf)}
    for k, child in sampled.items():
        outcomes[k] = (world_w, child)
    return Chance(outcomes)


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
            if any(cid in anc for cid in e.worlds.values() if cid is not None)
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
                for cid in e.worlds.values():
                    if cid is not None:
                        stack.append(cid)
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

    def link_existing(self, step, chance, value, target_id):
        parent = self.nodes[step.node_id]
        edge = parent.edges[step.edge_idx]
        edge.chance = bool(chance and parent.world < 0)
        child_world = int(step.world) if (chance or parent.world >= 0) else -1
        if edge.chance or parent.world >= 0:
            edge.world_values[int(step.world)] = float(value)
        edge.worlds[child_world] = int(target_id)
        self.nodes[target_id].parents.add(parent.id)

    def add_child(self, step, chance, turn, value, prior_sd, action_indices=(), child_labels=(),
                  child_prior=(), child_logits=(), thinking=(), child_leaves=(),
                  *, excluded_mass=0., innovation=0., state_key=None, sim_ref=None,
                  terminal=False, terminal_leaf=None):
        parent = self.nodes[step.node_id]
        edge = parent.edges[step.edge_idx]
        edge.chance = bool(chance and parent.world < 0)
        if edge.chance or parent.world >= 0:
            edge.world_values[int(step.world)] = float(value)
        if terminal or not len(child_labels):
            if not edge.chance:
                edge.terminal = True
            else:
                w = int(step.world)
                edge.worlds[w] = None
                edge.world_leaves[w] = edge.leaf if terminal_leaf is None else int(terminal_leaf)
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
        edge.worlds[child_world] = cid
        if state_key is not None:
            self.by_key[(state_key, child_world)] = cid
        return cid

    def _leaf_hull(self, leaf_idx, means, shifts):
        return [(-inf, float(shifts[leaf_idx]), float(means[leaf_idx]))]

    def edge_hull(self, edge, means, shifts, memo=None):
        if memo is None:
            memo = {}
        if not edge.worlds:
            return self._leaf_hull(edge.leaf, means, shifts)
        if not edge.chance:
            cid = next(iter(edge.worlds.values()))
            return self._leaf_hull(edge.leaf, means, shifts) if cid is None else self.node_hull(cid, means, shifts, memo)
        prior_w, world_w = chance_weights(len(edge.worlds), self.max_worlds)
        weights, hulls = [], []
        if prior_w > 0.:
            weights.append(prior_w)
            hulls.append(self._leaf_hull(edge.leaf, means, shifts))
        for w, cid in edge.worlds.items():
            weights.append(world_w)
            hulls.append(
                self._leaf_hull(edge.world_leaves.get(w, edge.leaf), means, shifts)
                if cid is None else self.node_hull(cid, means, shifts, memo)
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

    def dag_root_voi(self, means, shifts):
        return root_voi_from_envelopes(self.root_envelopes(means, shifts))

    def _edge_expr(self, edge):
        if not edge.worlds:
            return Leaf(edge.leaf)
        if not edge.chance:
            cid = next(iter(edge.worlds.values()))
            return Leaf(edge.leaf) if cid is None else self._node_expr(self.nodes[cid])
        sampled = {
            str(w): (Leaf(edge.world_leaves.get(w, edge.leaf)) if cid is None else self._node_expr(self.nodes[cid]))
            for w, cid in edge.worlds.items()
        }
        return chance_outcomes(sampled, Leaf(edge.leaf), self.max_worlds)

    def _node_expr(self, node):
        return Choice({i: self._edge_expr(e) for i, e in enumerate(node.edges)})

    def root_choice(self):
        return self._node_expr(self.nodes[0])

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
            if not edge.worlds:
                w = 0 if node.world < 0 else node.world
                out.append(Step(node.id, i, edge.action_idx, w, edge.leaf,
                                node.depth + 1, 'expand', path))
                continue
            if edge.chance and len(edge.worlds) < self.max_worlds:
                next_w = len(edge.worlds)
                out.append(Step(node.id, i, edge.action_idx, next_w, edge.leaf,
                                node.depth + 1, 'sample', f'{path} [W{next_w+1}]'))
            for w, cid in edge.worlds.items():
                if cid is not None:
                    tag = f'{path} [W{w+1}]' if edge.chance else path
                    self._collect_frontier(self.nodes[cid], tag, out, visited)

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
                    children = [build(self.nodes[cid]) for cid in e.worlds.values() if cid is not None]
                    edges.append(dict(
                        label=e.label, prior=e.prior, q=q, leaf_mean=float(means[e.leaf]),
                        sd=float(sds[e.leaf]), best=(i == best_i), chance=e.chance,
                        terminal=e.terminal, worlds=len(e.worlds), max_worlds=self.max_worlds,
                        children=children,
                    ))
            return dict(id=node.id, depth=node.depth, turn=node.turn, world=node.world,
                        label=node.label, value=node.value, prior_sd=node.prior_sd,
                        excluded_mass=node.excluded_mass, innovation=node.innovation,
                        thinking=list(node.thinking), spent=node.spent,
                        shared=shared, parents=len(node.parents), edges=edges)

        return build(self.nodes[0])
