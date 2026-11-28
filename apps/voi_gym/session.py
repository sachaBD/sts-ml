from dataclasses import replace
from functools import cache
from math import log

from agents.combat.search.voi_gym.evaluator import Q, thinking
from agents.combat.search.voi_gym.scorer import DEFAULT_SCORER
from agents.combat.search.voi_gym.table import (
    Belief, DEFAULT_INITIAL_SD_CAP, DEFAULT_PRIOR_SCALE, DEFAULT_PROBE_SD,
    DEFAULT_SHORTLIST, DecisionTable,
)
from environments.combat.card_duel import Duel, INTENTS, OPEN, RESPOND, SHOCKS, S, actions, margin, value

from .decision_view import DecisionView

DEFAULT_GYM_BUDGET = 12
DEFAULT_GYM_PRICE = .0005


def eval_duel_move(game, opener_idx):
    """Exact toy payoff for one opener, followed by the public greedy-Q response."""
    opener = OPEN[opener_idx]
    attack = game.root.attack_probability
    total = 0.
    for intent, prob in zip(INTENTS, (attack, 1. - attack)):
        _, policy = Q(replace(game.root, phase='Respond', opener=opener, intent=intent))
        response_idx = max(range(len(RESPOND)), key=policy.__getitem__)
        score = (margin(opener, intent, RESPOND[response_idx])
                 + game.matchup[opener_idx] + game.followup[opener_idx][response_idx])
        total += prob * sum(value(score + h) for h in SHOCKS) / len(SHOCKS)
    return total


class Session:
    def __init__(self, seed=0, budget=DEFAULT_GYM_BUDGET, price=DEFAULT_GYM_PRICE, *,
                 belief_factory=Belief, prior_scale=DEFAULT_PRIOR_SCALE,
                 initial_sd_cap=DEFAULT_INITIAL_SD_CAP, shortlist=DEFAULT_SHORTLIST,
                 probe_sd=DEFAULT_PROBE_SD, thinking_override=None, scorer=DEFAULT_SCORER):
        if budget < 0 or price < 0:
            raise ValueError('negative budget or price')
        self.seed, self.budget, self.price = seed, budget, price
        self.game = Duel(seed)
        self.evaluate = cache(Q)
        self.s_calls = 0
        self.spent = 0
        self.worlds = []
        v, p = self.evaluate(self.game.root)
        self.decision = DecisionTable(
            dict(value=v, logits=[log(pr) for pr in p], actions=OPEN,
                 thinking=thinking(self.game.root), turn=0),
            belief_factory=belief_factory, prior_scale=prior_scale,
            initial_sd_cap=initial_sd_cap, shortlist=shortlist, probe_sd=probe_sd,
            thinking_override=thinking_override, scorer=scorer,
            state_key=self.game.root, sim_ref=self.game.root,
        )
        self.view = DecisionView(self.decision, OPEN, v, p, budget, price, prior_scale, initial_sd_cap)
        self.history = []

    def _world(self, w_id):
        while len(self.worlds) <= w_id:
            self.worlds.append(self.game.sample())
        return self.worlds[w_id]

    def snapshot(self):
        return dict(seed=self.seed, **self.view.snapshot(
            self.spent, self.evaluate.cache_info().misses, self.s_calls))

    def candidates(self):
        return self.view.candidates(self.spent)

    def advance_one(self, state, action, w_id):
        if state.world is None:
            state = replace(state, world=self._world(w_id).world)
        path = []
        while True:
            self.s_calls += 1
            state = S(state, action)
            path.append(dict(action=action, state=state.intent if state.phase == 'Respond' else state.phase))
            legal = actions(state)
            if len(legal) != 1:
                return state, legal, path
            action, = legal

    def execute_step(self, d, chosen):
        node = d.tree.nodes[chosen.node_id]
        state = node.sim_ref
        legal = actions(state)
        action = legal[chosen.action_idx]
        nxt, next_legal, path = self.advance_one(state, action, chosen.world)
        chance = state.phase == 'Open'
        turn = 1 if nxt.phase in ('Next turn', 'Terminal') else 0
        if nxt.phase == 'Terminal':
            val = value(nxt.score)
            observed, predicted = d.observe_step(chosen, value=val, chance=chance, turn=turn, terminal=True)
        elif nxt.phase == 'Next turn':
            val, _ = self.evaluate(nxt)
            observed, predicted = d.observe_step(chosen, value=val, chance=chance, turn=turn, terminal=True)
        else:
            pub = replace(nxt, world=None)
            val, p = self.evaluate(pub)
            observed, predicted = d.observe_step(
                chosen, value=val, chance=chance, turn=turn,
                actions=next_legal, logits=[log(pr) for pr in p],
                thinking=thinking(pub), state_key=pub, sim_ref=nxt,
            )
        return observed, predicted, path

    def step(self):
        d = self.decision
        chosen = d.select(self.price, self.budget - self.spent)
        if chosen is None:
            return None
        observed, predicted, path = self.execute_step(d, chosen)
        self.spent += 1
        row = dict(id=chosen.key, label=chosen.path, depth=chosen.depth, world=chosen.world,
                   observation=observed, predicted=predicted, path=path)
        self.history.append(row)
        return row

    def grade(self):
        prior = int(self.decision.actions[0])
        selected = self.decision.best_move()
        values = [eval_duel_move(self.game, move) for move in range(len(OPEN))]
        return dict(no_search=values[prior], search=values[selected], oracle=max(values))
