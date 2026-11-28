import numpy as np

from agents.combat.search.voi_gym.table import DEFAULT_INITIAL_SD_CAP, DEFAULT_PRIOR_SCALE


class DecisionView:
    def __init__(self, table, labels, root_value, prior, budget, price,
                 prior_scale=DEFAULT_PRIOR_SCALE, initial_sd_cap=DEFAULT_INITIAL_SD_CAP):
        self.table, self.labels = table, labels
        self.root_value, self.prior = root_value, prior
        self.budget, self.price = budget, price
        self.prior_scale, self.initial_sd_cap = prior_scale, initial_sd_cap

    def snapshot(self, spent, q_calls, s_calls):
        t = self.table
        b = t.belief
        k = len(t.actions)
        weights = np.exp(b.log_weights)
        scale_var = float(weights @ b.scales**2)
        all_sds = np.sqrt(np.maximum(0., scale_var * b.cov.diagonal()))
        backed = t.root_values()
        root_cov = b.cov[:k, :k]
        return dict(
            spent=spent, budget=self.budget, price=self.price,
            shortlist=t.shortlist, probe_sd=t.probe_sd,
            move=self.labels[t.best_move()],
            root_q={self.labels[a]: float(v) for a, v in zip(t.actions, backed)},
            leaf_mean={self.labels[a]: float(b.mean[i]) for i, a in enumerate(t.actions)},
            actions=[self.labels[a] for a in t.actions],
            root_value=self.root_value, prior_scale=self.prior_scale,
            initial_sd_cap=self.initial_sd_cap, prior_sd=t.prior_sd,
            thinking=list(t.thinking), thinking_override=t.thinking_override,
            realized_gain=t.realized_gain(),
            has_learned_scorer=(t.scorer.imm_head is not None or t.scorer.cont_head is not None),
            excluded_mass=float(t.tree.nodes[0].excluded_mass),
            prior={a: p for a, p in zip(self.labels, self.prior)},
            scales=b.scales.tolist(), weights=weights.tolist(),
            covariance=root_cov.tolist(),
            sd={self.labels[a]: float(all_sds[i]) for i, a in enumerate(t.actions)},
            tree=t.tree.serialize(b.mean, all_sds),
            q_calls=q_calls, s_calls=s_calls,
        )

    def candidates(self, spent):
        return self.table.candidates(self.price, self.budget - spent)
