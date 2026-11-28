"""Summarize paired fight results; resample starts within each encounter."""
import argparse
import json
from pathlib import Path

import numpy as np


def summarize(rows):
    ids = [r['fight_id'] for r in rows]
    if len(ids) != len(set(ids)) or not ids:
        raise ValueError('expected distinct, nonempty fights')
    prices = [a['price'] for a in rows[0]['arms']]
    if (len(prices) < 2 or prices[0] is not None or None in prices[1:]
            or len(set(prices)) != len(prices)
            or any([a['price'] for a in r['arms']] != prices for r in rows)):
        raise ValueError('unpaired operating points')
    wins = np.array([[a['win'] for a in r['arms']] for r in rows], dtype=int)
    boss = np.array([r['encounter'] for r in rows])
    rng = np.random.default_rng(120)
    counts = np.zeros((4000, len(prices)))
    for k in np.unique(boss):
        w = wins[boss == k]
        counts += w[rng.integers(len(w), size=(len(counts), len(w)))].sum(axis=1)
    delta = counts - counts[:,[0]]
    baseline_requests = np.mean([r['arms'][0]['requests'] for r in rows])
    for j, price in enumerate(prices):
        arms = [r['arms'][j] for r in rows]
        mean_requests = np.mean([a['requests'] for a in arms])
        yield dict(policy='greedy_network' if price is None else 'voi', price=price,
                   fights=len(ids), wins=int(wins[:, j].sum()), win_rate=wins[:, j].mean(),
                   win_rate_delta=(wins[:, j] - wins[:, 0]).mean(),
                   paired_bootstrap_95=np.quantile(delta[:, j] / len(ids), [.025, .975]).tolist(),
                   mean_requests=mean_requests, mean_request_delta=mean_requests - baseline_requests,
                   mean_probes=np.mean([a['probes'] for a in arms]), capped=sum(a['capped'] for a in arms))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    args = parser.parse_args()
    with args.results.open() as f:
        for result in summarize([json.loads(line) for line in f]):
            print(json.dumps(result))
