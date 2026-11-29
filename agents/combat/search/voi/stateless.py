"""Record one real decision's evidence; reconstruct search prices on demand."""
from .backup import BackupConfig, estimate_tree
from .chance_lookahead import buy_with_resample_option
from .probe_forecast import CorrelatedForecast, Forecast, LocalForecast
from .probe_pricing import buy_eval, price_evals
from .priors import DEFAULT_INITIAL_SD_CAP, DEFAULT_PROBE_SD, DEFAULT_SHORTLIST, node_priors
from .tree import DEFAULT_MAX_WORLDS, SearchTree


class StatelessDecision:
    def __init__(self, root, *, config=BackupConfig(), forecast: Forecast | None = None,
                 shortlist=DEFAULT_SHORTLIST, initial_sd_cap=DEFAULT_INITIAL_SD_CAP,
                 max_worlds=DEFAULT_MAX_WORLDS, max_depth=8, sim_ref=None, chance_lookahead=False):
        self.config = config
        self.chance_lookahead = chance_lookahead
        if forecast is None:
            forecast = CorrelatedForecast() if config.observation_model else LocalForecast(DEFAULT_PROBE_SD)
        self.forecast = forecast
        self.shortlist = shortlist
        self.initial_sd_cap = initial_sd_cap
        value = float(root['value'])
        order, prior, logits, _, sd, excluded = self._priors(value, root['logits'])
        self.actions = tuple(int(i) for i in order)
        labels = root.get('actions') or tuple(map(str, range(len(root['logits']))))
        self.tree = SearchTree(root.get('turn', 0), order, [labels[i] for i in order], value,
                               prior, logits, root.get('thinking') or (), sd, (None,) * len(order),
                               excluded_mass=excluded, state_key=root.get('key'), sim_ref=sim_ref,
                               max_worlds=max_worlds, max_depth=max_depth)

    def _priors(self, value, logits):
        return node_priors(value, logits, self.shortlist, self.config.prior_scale, self.initial_sd_cap)

    def candidates(self):
        return price_evals(self.tree, self.forecast, self.config)

    def select(self, price, remaining):
        if remaining < 1:
            return None
        candidates = self.candidates()
        one_probe = buy_eval(candidates, price)
        if one_probe is not None or remaining < 2 or not self.chance_lookahead:
            return one_probe
        return buy_with_resample_option(self.tree, self.config, self.forecast, price, candidates)

    def observe_step(self, step, *, value, chance, turn=0, actions=(), logits=(),
                     thinking=(), state_key=None, sim_ref=None, terminal=False):
        self.tree.add_spend(step.node_id)
        existing, is_cycle = self.tree.find_transposition(step.node_id, chance, step.world, state_key)
        if terminal or is_cycle or not len(logits):
            self.tree.add_child(step, chance, turn, value, 0., terminal=terminal)
        elif existing is not None:
            self.tree.link_existing(step, chance, value, existing)
        else:
            order, prior, retained_logits, _, sd, excluded = self._priors(value, logits)
            self.tree.add_child(step, chance, turn, value, sd, order, [actions[i] for i in order],
                                prior, retained_logits, thinking, (None,) * len(order),
                                excluded_mass=excluded, state_key=state_key, sim_ref=sim_ref)

    def best_move(self):
        root_values = estimate_tree(self.tree, self.config).root_values
        return self.actions[max(range(len(root_values)), key=root_values.__getitem__)]
