"""Pure-NumPy CPU row feature extraction and standardized Ridge residual scorer.

Decomposes every candidate step e against Score(STOP) == 0:
    Score(e | T, B, lambda) = (voi_1(e) - lambda) + r_imm(phi_imm(e, T)) + 1[B > 1] * r_cont(phi_cont(e, T, B, lambda))
with zero simulator or neural-network dependency.
"""
from dataclasses import dataclass
import json
from math import log1p
from pathlib import Path

import numpy as np

THINKING_BUDGETS = (8., 24., 64., 160.)
STRESS_MULTIPLIER = 2.5
SCORER_VERSION = 1

IMM_FEATURE_NAMES = (
    'voi_1',
    'flip_prob_1',
    'predictive_sd',
    'is_sample',
    'depth_norm',
    'edge_prior',
    'parent_explored_mass',
    'parent_excluded_mass',
    'world_coverage',
    'touches_leader',
    'touches_challenger',
    'leader_margin',
    'best_touched_gap',
    'local_gap',
    'parent_abs_innovation',
    'parent_has_thinking',
    'parent_g8',
    'root_has_thinking',
    'root_g8',
)

CONT_FEATURE_NAMES = (
    'log_rem_budget',
    'rem_cost_cap',
    'voi_1',
    'voi_stress',
    'stress_unlock',
    'best_other_voi_1',
    'is_sample',
    'depth_norm',
    'edge_prior',
    'parent_explored_mass',
    'parent_excluded_mass',
    'world_coverage',
    'touches_leader',
    'touches_challenger',
    'leader_margin',
    'best_touched_gap',
    'local_gap',
    'parent_has_thinking',
    'parent_g8',
    'parent_g24',
    'parent_g64',
    'parent_g160',
    'parent_window_gain',
    'parent_realized_gain',
    'parent_spend_frac',
    'root_has_thinking',
    'root_g8',
    'root_g24',
    'root_g64',
    'root_g160',
    'root_window_gain',
    'root_realized_gain',
    'root_spend_frac',
    'interior_count_norm',
    'interior_window_gain_max',
    'ix_parent_win_x_stress',
    'ix_root_win_x_stress',
    'ix_parent_win_x_prior',
    'ix_leader_x_margin',
    'ix_challenger_x_gap',
)


def thinking_at(thinking, budget):
    """Piecewise-linear interpolation of signed ThinkingHead forecast on [0, 160], clamped beyond 160."""
    if len(thinking) != len(THINKING_BUDGETS) or budget <= 0.:
        return 0.
    b = float(budget)
    knots_b = (0., *THINKING_BUDGETS)
    knots_g = (0., *(float(x) for x in thinking))
    if b >= knots_b[-1]:
        return knots_g[-1]
    for b0, b1, g0, g1 in zip(knots_b, knots_b[1:], knots_g, knots_g[1:]):
        if b <= b1:
            t = (b - b0) / (b1 - b0)
            return g0 + t * (g1 - g0)
    return knots_g[-1]


def thinking_window_gain(thinking, spent, extra_budget):
    """Signed forecast change from current node spend s_u to min(160, s_u + extra_budget)."""
    if extra_budget <= 0 or len(thinking) != len(THINKING_BUDGETS):
        return 0.
    s0 = max(0., float(spent))
    return thinking_at(thinking, s0 + float(extra_budget)) - thinking_at(thinking, s0)


def _node_thinking_stats(tree, node, means, memo, extra_budget):
    has_th = 1. if len(node.thinking) == len(THINKING_BUDGETS) else 0.
    g = tuple(float(x) for x in node.thinking) if has_th else (0., 0., 0., 0.)
    win = thinking_window_gain(g, node.spent, extra_budget) if has_th else 0.
    realized = tree.realized_gain(node.id, means, memo)
    spend_frac = min(1., float(node.spent) / 24.)
    return has_th, g, win, realized, spend_frac


def extract_row_features(tree, means, base_rows, remaining, price):
    """Compute (X_imm, X_cont) matrices of shape (N, d_imm) and (N, d_cont) for all frontier rows."""
    n_rows = len(base_rows)
    if n_rows == 0:
        return np.zeros((0, len(IMM_FEATURE_NAMES))), np.zeros((0, len(CONT_FEATURE_NAMES)))

    memo = {}
    root_qs = np.array([tree.edge_value(e, means, memo) for e in tree.nodes[0].edges], dtype=float)
    r_star = int(np.argmax(root_qs))
    runner_up_q = max((float(q) for i, q in enumerate(root_qs) if i != r_star), default=float(root_qs[r_star]))
    leader_margin = float(root_qs[r_star] - runner_up_q)

    rem_extra = max(0, int(remaining) - 1)
    log_rem = log1p(rem_extra)
    rem_cost_cap = rem_extra * float(price)

    root_node = tree.nodes[0]
    r_has, r_g, r_win, r_real, r_spend = _node_thinking_stats(tree, root_node, means, memo, rem_extra)

    imm_rows = np.zeros((n_rows, len(IMM_FEATURE_NAMES)), dtype=float)
    cont_rows = np.zeros((n_rows, len(CONT_FEATURE_NAMES)), dtype=float)

    voi_list = [float(r['voi_1']) for r in base_rows]
    max_depth = max(1, tree.max_depth)
    max_worlds = max(1, tree.max_worlds)

    for idx, row in enumerate(base_rows):
        nid = int(row['node_id'])
        eidx = int(row['edge_idx'])
        parent = tree.nodes[nid]
        edge = parent.edges[eidx]

        voi_1 = float(row['voi_1'])
        voi_stress = float(row['voi_stress'])
        stress_unlock = max(0., voi_stress - voi_1)
        flip_prob_1 = float(row['flip_prob_1'])
        pred_sd = float(row['predictive_sd'])
        is_sample = 1. if row['kind'] == 'sample' else 0.
        depth_norm = float(row['depth']) / max_depth

        edge_prior = float(edge.prior)
        explored_mass = sum(float(e.prior) for e in parent.edges if e.outcome_count or e.terminal)
        excluded_mass = float(parent.excluded_mass)
        world_cov = edge.outcome_count / max_worlds

        touched = tree.root_reach(nid, eidx)
        touches_leader = 1. if r_star in touched else 0.
        touches_challenger = 1. if any(r != r_star for r in touched) else 0.
        best_touched_gap = min((float(root_qs[r_star] - root_qs[r]) for r in touched), default=0.)

        parent_qs = [tree.edge_value(e, means, memo) for e in parent.edges]
        local_gap = float(max(parent_qs) - parent_qs[eidx]) if parent_qs else 0.
        parent_abs_innov = abs(float(parent.innovation))

        p_has, p_g, p_win, p_real, p_spend = _node_thinking_stats(tree, parent, means, memo, rem_extra)

        anc = tree.ancestors(nid)
        interior_ids = [aid for aid in anc if aid not in (0, nid)]
        interior_count_norm = min(1., len(interior_ids) / 4.)
        interior_win_max = max(
            (_node_thinking_stats(tree, tree.nodes[aid], means, memo, rem_extra)[2] for aid in interior_ids),
            default=0.,
        )

        best_other_voi = max((v for j, v in enumerate(voi_list) if j != idx), default=0.)

        imm_rows[idx] = (
            voi_1, flip_prob_1, pred_sd, is_sample, depth_norm,
            edge_prior, explored_mass, excluded_mass, world_cov,
            touches_leader, touches_challenger, leader_margin, best_touched_gap,
            local_gap, parent_abs_innov,
            p_has, p_g[0], r_has, r_g[0],
        )

        cont_rows[idx] = (
            log_rem, rem_cost_cap, voi_1, voi_stress, stress_unlock, best_other_voi,
            is_sample, depth_norm, edge_prior, explored_mass, excluded_mass, world_cov,
            touches_leader, touches_challenger, leader_margin, best_touched_gap, local_gap,
            p_has, p_g[0], p_g[1], p_g[2], p_g[3], p_win, p_real, p_spend,
            r_has, r_g[0], r_g[1], r_g[2], r_g[3], r_win, r_real, r_spend,
            interior_count_norm, interior_win_max,
            p_win * voi_stress,
            r_win * voi_stress,
            p_win * edge_prior,
            touches_leader * leader_margin,
            touches_challenger * best_touched_gap,
        )

    return imm_rows, cont_rows


@dataclass(frozen=True)
class LinearHead:
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    bias: float

    def predict(self, x):
        z = (np.asarray(x, dtype=float) - self.mean) / self.scale
        return z @ self.weights + self.bias

    def to_dict(self):
        return dict(
            mean=self.mean.tolist(),
            scale=self.scale.tolist(),
            weights=self.weights.tolist(),
            bias=float(self.bias),
        )

    @classmethod
    def from_dict(cls, data, expected_dim):
        mean = np.asarray(data['mean'], dtype=float)
        scale = np.asarray(data['scale'], dtype=float)
        weights = np.asarray(data['weights'], dtype=float)
        if mean.shape != (expected_dim,) or scale.shape != (expected_dim,) or weights.shape != (expected_dim,):
            raise ValueError(f'expected head dimension {expected_dim}')
        if np.any(scale <= 0) or not (np.isfinite(mean).all() and np.isfinite(scale).all() and np.isfinite(weights).all()):
            raise ValueError('invalid head parameters')
        return cls(mean=mean, scale=scale, weights=weights, bias=float(data['bias']))


def fit_ridge_head(x, y, alpha=.25, sample_weight=None):
    """Fit a standardized Ridge regression head in closed form (alpha regularizes unit-variance features)."""
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if x_arr.ndim != 2 or len(x_arr) == 0 or len(x_arr) != len(y_arr):
        raise ValueError('invalid training matrices')
    if alpha <= 0 or not np.isfinite(alpha):
        raise ValueError('alpha regularization must be positive')
    w = np.ones(len(y_arr), dtype=float) if sample_weight is None else np.asarray(sample_weight, dtype=float)
    if w.shape != (len(y_arr),) or np.any(w < 0) or w.sum() <= 0:
        raise ValueError('invalid sample weights')
    w = w / w.sum()

    mean = w @ x_arr
    centered = x_arr - mean
    var = w @ (centered ** 2)
    scale = np.where(var > 1e-12, np.sqrt(var), 1.)
    z = centered / scale

    y_mean = float(w @ y_arr)
    y_centered = y_arr - y_mean
    zw = z * w[:, None]
    gram = zw.T @ z + float(alpha) * np.eye(x_arr.shape[1])
    rhs = zw.T @ y_centered
    coef = np.linalg.solve(gram, rhs)
    return LinearHead(mean=mean, scale=scale, weights=coef, bias=y_mean)


@dataclass(frozen=True)
class RowScorer:
    """Pure-NumPy row scorer combining analytical (voi_1 - lambda) with optional learned residuals."""
    imm_head: LinearHead | None = None
    cont_head: LinearHead | None = None

    def score_rows(self, tree, means, base_rows, remaining, price):
        """Return list of dicts with net_1, r_imm, r_cont, and total score against STOP == 0."""
        n = len(base_rows)
        if n == 0:
            return []
        need_features = self.imm_head is not None or (self.cont_head is not None and remaining > 1)
        if need_features:
            x_imm, x_cont = extract_row_features(tree, means, base_rows, remaining, price)
            r_imm = self.imm_head.predict(x_imm) if self.imm_head is not None else np.zeros(n)
            r_cont = (self.cont_head.predict(x_cont)
                      if (self.cont_head is not None and remaining > 1) else np.zeros(n))
        else:
            r_imm = np.zeros(n)
            r_cont = np.zeros(n)

        lam = float(price)
        scored = []
        for i, row in enumerate(base_rows):
            net_1 = float(row['voi_1']) - lam
            imm_val = float(r_imm[i])
            cont_val = float(r_cont[i]) if remaining > 1 else 0.
            total = net_1 + imm_val + cont_val
            scored.append(dict(
                **row,
                net_1=net_1,
                r_imm=imm_val,
                r_cont=cont_val,
                gain=float(row['voi_1']) + imm_val + cont_val,
                net=total,
                score=total,
            ))
        return sorted(scored, key=lambda r: (r['score'], -r['depth']), reverse=True)

    def to_dict(self):
        return dict(
            version=SCORER_VERSION,
            imm_features=list(IMM_FEATURE_NAMES),
            cont_features=list(CONT_FEATURE_NAMES),
            imm_head=None if self.imm_head is None else self.imm_head.to_dict(),
            cont_head=None if self.cont_head is None else self.cont_head.to_dict(),
        )

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, allow_nan=False) + '\n')

    @classmethod
    def from_dict(cls, data):
        if data.get('version') != SCORER_VERSION:
            raise ValueError(f'unsupported scorer version: {data.get("version")!r}')
        if (tuple(data.get('imm_features', ())) != IMM_FEATURE_NAMES or
                tuple(data.get('cont_features', ())) != CONT_FEATURE_NAMES):
            raise ValueError('scorer feature schema mismatch')
        imm = None if data.get('imm_head') is None else LinearHead.from_dict(data['imm_head'], len(IMM_FEATURE_NAMES))
        cont = None if data.get('cont_head') is None else LinearHead.from_dict(data['cont_head'], len(CONT_FEATURE_NAMES))
        return cls(imm_head=imm, cont_head=cont)

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text()))


DEFAULT_SCORER = RowScorer()
