"""Paired gym benchmark across seeds."""
import argparse
import json
from pathlib import Path
from statistics import mean, stdev

from agents.combat.search.voi_gym.scorer import DEFAULT_SCORER, RowScorer
from agents.combat.search.voi_gym.table import Belief, adaptive_belief

from .session import Session


def benchmark(n, budget, price, adaptive, scorer=DEFAULT_SCORER):
    gains, costs, values = [], [], []
    for seed in range(n):
        s = Session(seed, budget, price, belief_factory=adaptive_belief if adaptive else Belief, scorer=scorer)
        while s.step() is not None:
            pass
        values.append(s.grade())
        gains.append(values[-1]['search'] - values[-1]['no_search'])
        costs.append(s.spent)
    gain = mean(gains)
    half = 1.96 * stdev(gains) / n**.5
    return dict(seeds=n, budget=budget, price=price, adaptive=adaptive, mean_steps=mean(costs),
                **{k: mean(v[k] for v in values) for k in values[0]},
                paired_gain=gain, paired_normal_95=[gain - half, gain + half])


if __name__ == '__main__':
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--seeds', type=int, default=128)
    p.add_argument('--budget', type=int, default=12)
    p.add_argument('--prices', type=float, nargs='+', default=[.003, .001])
    p.add_argument('--scorer', type=Path)
    p.add_argument('--adaptive-scale', action='store_true')
    args = p.parse_args()
    if args.seeds < 2:
        p.error('at least two seeds needed for a paired interval')
    scorer = RowScorer.load(args.scorer) if args.scorer else DEFAULT_SCORER
    for price in args.prices:
        print(json.dumps(benchmark(args.seeds, args.budget, price, args.adaptive_scale, scorer)), flush=True)
