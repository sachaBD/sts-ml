"""Summarize paired fight results; resample starts within each encounter."""
import argparse
import json
from pathlib import Path

import numpy as np


def summarize(rows):
    ids = [r['fight_id'] for r in rows]
    if len(ids) != len(set(ids)) or not ids:
        raise ValueError('expected distinct, nonempty fights')
    def key(arm):
        return arm['price'], arm.get('backup', 'belief')

    points = [key(a) for a in rows[0]['arms']]
    if (len(points) < 2 or points[0] != (None, 'belief') or any(p is None for p, _ in points[1:])
            or len(set(points)) != len(points)
            or any(b not in ('belief', 'stateless') or (p, 'belief') not in points for p, b in points)
            or any([key(a) for a in r['arms']] != points for r in rows)):
        raise ValueError('unpaired operating points')
    wins = np.array([[a['win'] for a in r['arms']] for r in rows], dtype=int)
    boss = np.array([r['encounter'] for r in rows])
    rng = np.random.default_rng(120)
    counts = np.zeros((4000, len(points)))
    for k in np.unique(boss):
        w = wins[boss == k]
        counts += w[rng.integers(len(w), size=(len(counts), len(w)))].sum(axis=1)
    for j, (price, backup) in enumerate(points):
        ref = points.index((price, 'belief')) if backup == 'stateless' else 0
        arms = [r['arms'][j] for r in rows]
        mean_requests = np.mean([a['requests'] for a in arms])
        baseline_requests = np.mean([r['arms'][ref]['requests'] for r in rows])
        diagnostics = {}
        if 'elapsed_seconds' in arms[0]:
            diagnostics.update(mean_elapsed_seconds=np.mean([a['elapsed_seconds'] for a in arms]),
                               probe_caps=sum(a['probe_caps'] for a in arms))
        if 'backup' in arms[0]:
            decisions = sum(a['decisions'] for a in arms)
            diagnostics.update(backup=backup, compared_to='belief' if ref else 'greedy_network',
                               decisions=decisions, disagreements=sum(a['disagreements'] for a in arms),
                               nested_rolls=sum(a['nested_rolls'] for a in arms),
                               mean_root_value_delta=(sum(a['root_value_delta_sum'] for a in arms) / decisions
                                                      if decisions else None))
        yield dict(policy='greedy_network' if price is None else 'voi', price=price,
                   fights=len(ids), wins=int(wins[:, j].sum()), win_rate=wins[:, j].mean(),
                   win_rate_delta=(wins[:, j] - wins[:, ref]).mean(),
                   paired_bootstrap_95=np.quantile((counts[:, j] - counts[:, ref]) / len(ids),
                                                   [.025, .975]).tolist(),
                   mean_requests=mean_requests, mean_request_delta=mean_requests - baseline_requests,
                   mean_probes=np.mean([a['probes'] for a in arms]), capped=sum(a['capped'] for a in arms),
                   **diagnostics)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    args = parser.parse_args()
    with args.results.open() as f:
        for result in summarize([json.loads(line) for line in f]):
            print(json.dumps(result))
