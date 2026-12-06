import argparse
from itertools import islice
import json
from math import isfinite
from pathlib import Path
import subprocess

from agents.combat.search.voi.scorer import DEFAULT_SCORER, RowScorer
from agents.combat.search.voi.table import (
    Belief, DEFAULT_INITIAL_SD_CAP, DEFAULT_PRIOR_SCALE, DEFAULT_PROBE_SD,
    DEFAULT_SHORTLIST, adaptive_belief,
)
from apps.voi_combat.client import exchange

from .decision import decision_probes


def record_decision(proc, root, price, budget, **selector_settings):
    probes = decision_probes(root, price, budget, **selector_settings)
    try:
        command = next(probes)
        while True:
            command = probes.send(exchange(proc, command))
    except StopIteration as done:
        return done.value


def record_fight(proc, row, price, budget, **selector_settings):
    start = row['state']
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
