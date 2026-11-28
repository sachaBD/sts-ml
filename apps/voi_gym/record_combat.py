import argparse
from collections import Counter
from itertools import islice
import json
from math import isfinite
from pathlib import Path
import subprocess

from agents.combat.search.voi_gym.scorer import DEFAULT_SCORER, RowScorer
from agents.combat.search.voi_gym.table import (
    Belief, DEFAULT_INITIAL_SD_CAP, DEFAULT_PRIOR_SCALE, DEFAULT_PROBE_SD,
    DEFAULT_SHORTLIST, DecisionTable, adaptive_belief,
)
from agents.combat.search.voi_gym.tree import softmax
from apps.voi_combat.benchmark import exchange

from .decision_view import DecisionView


def action_labels(actions):
    names = [' '.join(action.split()) for action in actions]
    counts = Counter(names)
    return [name if counts[name] == 1 else f'{name} [{i+1}]' for i, name in enumerate(names)]


def record_decision(proc, root, price, budget, **selector_settings):
    labels = action_labels(root['actions'])
    table = DecisionTable(dict(root, actions=labels), sim_ref=0, **selector_settings)
    view = DecisionView(table, labels, root['value'], softmax(root['logits']).tolist(), budget, price,
                        selector_settings.get('prior_scale', DEFAULT_PRIOR_SCALE),
                        selector_settings.get('initial_sd_cap', DEFAULT_INITIAL_SD_CAP))
    q_calls, s_calls, spent = root['requests'], 0, 0
    observation = None
    frames = []
    while True:
        chosen = table.select(price, budget - spent)
        frames.append(dict(state=view.snapshot(spent, q_calls, s_calls), rows=view.candidates(spent),
                           selected=chosen.key if chosen else None, observation=observation))
        if chosen is None:
            break
        parent_slot = int(table.tree.nodes[chosen.node_id].sim_ref)
        cmd = {'step': {'node': parent_slot, 'action': chosen.action_idx, 'world': chosen.world}}
        result = exchange(proc, cmd)
        next_labels = action_labels(result.get('actions', ()))
        observed, predicted = table.observe_step(
            chosen,
            value=result['value'],
            chance=result['chance'],
            turn=result['turn'],
            actions=next_labels,
            logits=result.get('logits', ()),
            thinking=result.get('thinking', ()),
            state_key=result.get('key'),
            sim_ref=result['slot'],
            terminal=result['terminal'],
        )
        q_calls += result['requests']
        s_calls += len(result.get('path', ()))
        spent += 1
        observation = dict(
            id=chosen.key, label=chosen.path, depth=chosen.depth, world=chosen.world,
            command=cmd, observation=observed, predicted=predicted,
            path=result.get('path', ()), terminal=result['terminal'], requests=result['requests'],
        )
    shortlisted = set(table.actions)
    excluded = [label for i, label in enumerate(labels) if i not in shortlisted]
    return (dict(turn=root['turn'], step=root['step'], frames=frames, excluded=excluded, combat=root['combat']),
            table.best_move(), q_calls)


def record_fight(proc, row, price, budget, **selector_settings):
    start = row['start']
    root = exchange(proc, start)
    decisions = []
    requests = 0
    while 'win' not in root:
        replay, move, used = record_decision(proc, root, price, budget, **selector_settings)
        decisions.append(replay)
        requests += used
        root = exchange(proc, {'play': move})
    if requests != root['requests']:
        raise ValueError('decision counts do not match fight request total')
    return dict(id=row['fight_id'], encounter=start['encounter'], decisions=decisions, **root)


def main():
    parser = argparse.ArgumentParser()
    for name in ('bridge', 'model', 'starts', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--limit', type=int, default=3)
    parser.add_argument('--price', type=float, default=.0005)
    parser.add_argument('--budget', type=int, default=12)
    parser.add_argument('--shortlist', type=int, default=DEFAULT_SHORTLIST)
    parser.add_argument('--probe-sd', type=float, default=DEFAULT_PROBE_SD)
    parser.add_argument('--prior-scale', type=float, default=DEFAULT_PRIOR_SCALE)
    parser.add_argument('--initial-sd-cap', type=float, default=DEFAULT_INITIAL_SD_CAP)
    parser.add_argument('--scorer', type=Path)
    parser.add_argument('--adaptive-scale', action='store_true')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    if args.limit < 1 or not 0 <= args.budget <= 256 or not isfinite(args.price) or args.price < 0:
        parser.error('invalid limit, budget, or price')
    if not (1 <= args.shortlist <= 40 and 0 < args.probe_sd <= 1
            and 0 <= args.prior_scale <= 1 and 0 <= args.initial_sd_cap <= .5):
        parser.error('invalid selector settings')
    scorer = RowScorer.load(args.scorer) if args.scorer else DEFAULT_SCORER
    mode = 'w' if args.overwrite else 'x'
    with args.starts.open() as starts, args.out.open(mode) as out:
        with subprocess.Popen([args.bridge, args.model, '--trace'], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, text=True) as proc:
            try:
                for line in islice(starts, args.limit):
                    fight = record_fight(proc, json.loads(line), args.price, args.budget,
                                         shortlist=args.shortlist, probe_sd=args.probe_sd,
                                         prior_scale=args.prior_scale, initial_sd_cap=args.initial_sd_cap,
                                         scorer=scorer,
                                         belief_factory=adaptive_belief if args.adaptive_scale else Belief)
                    print(json.dumps(fight, allow_nan=False), file=out, flush=True)
            finally:
                proc.stdin.close()
            if proc.wait():
                raise RuntimeError('bridge failed')


if __name__ == '__main__':
    main()
