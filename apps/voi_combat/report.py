"""Summarize paired fight results; resample starts within each encounter."""
import argparse
import json
from pathlib import Path

import numpy as np


def arm_key(arm):
    return arm['price'], arm.get('backup', arm.get('selector', 'belief'))


def paired_points(rows):
    """Require every fight to contain the same ordered arms and their references."""
    ids = [r['fight_id'] for r in rows]
    if len(ids) != len(set(ids)) or not ids:
        raise ValueError('expected distinct, nonempty fights')
    points = [arm_key(a) for a in rows[0]['arms']]
    if (len(points) < 2 or points[0] != (None, 'belief') or any(p is None for p, _ in points[1:])
            or len(set(points)) != len(points)
            or any(b not in ('belief', 'stateless', 'one_eval', 'correlated', 'legacy', 'chance_lookahead', 'hysteresis') for _, b in points)
            or any(b in ('chance_lookahead', 'hysteresis') and (p, 'correlated') not in points for p, b in points)
            or any(b == 'stateless' and (p, 'belief') not in points for p, b in points)
            or any([arm_key(a) for a in r['arms']] != points for r in rows)):
        raise ValueError('unpaired operating points')
    return points


def bootstrap_totals(values, encounters, *, draws=4000, seed=120):
    """Resample paired outcomes within each encounter, using the same starts for every arm."""
    rng = np.random.default_rng(seed)
    counts = np.zeros((draws, values.shape[1]))
    for encounter in np.unique(encounters):
        outcomes = values[encounters == encounter]
        indices = rng.integers(len(outcomes), size=(draws, len(outcomes)))
        counts += outcomes[indices].sum(axis=1)
    return counts


def arm_diagnostics(arms, reference_policy):
    """Include optional diagnostics without requiring them in older journals."""
    diagnostics = {}
    if 'selector' in arms[0]:
        diagnostics['selector'] = arms[0]['selector']
    if 'elapsed_seconds' in arms[0]:
        diagnostics.update(mean_elapsed_seconds=np.mean([a['elapsed_seconds'] for a in arms]),
                           probe_caps=sum(a['probe_caps'] for a in arms))
    if 'backup' in arms[0]:
        decisions = sum(a['decisions'] for a in arms)
        value_delta = sum(a['root_value_delta_sum'] for a in arms)
        diagnostics.update(backup=arms[0]['backup'], compared_to=reference_policy,
                           decisions=decisions, disagreements=sum(a['disagreements'] for a in arms),
                           nested_rolls=sum(a['nested_rolls'] for a in arms),
                           mean_root_value_delta=value_delta / decisions if decisions else None)
    return diagnostics


def summarize_pair(arms, reference, bootstrap_win_deltas):
    """Summarize one operating point against its paired reference arm."""
    price = arms[0]['price']
    n = len(arms)
    wins = sum(a['win'] for a in arms)
    wins_delta = wins - sum(a['win'] for a in reference)
    mean_requests = np.mean([a['requests'] for a in arms])
    reference_requests = np.mean([a['requests'] for a in reference])
    reference_policy = 'greedy_network' if reference[0]['price'] is None else arm_key(reference[0])[1]
    return dict(reference=reference_policy, policy='greedy_network' if price is None else 'voi', price=price,
                fights=n, wins=wins, win_rate=wins / n, win_rate_delta=wins_delta / n,
                paired_bootstrap_95=np.quantile(bootstrap_win_deltas / n, [.025, .975]).tolist(),
                mean_requests=mean_requests, mean_request_delta=mean_requests - reference_requests,
                mean_probes=np.mean([a['probes'] for a in arms]), capped=sum(a['capped'] for a in arms),
                **arm_diagnostics(arms, reference_policy))


def summarize(rows):
    points = paired_points(rows)
    arms_by_point = dict(zip(points, zip(*(r['arms'] for r in rows))))
    wins = np.array([[a['win'] for a in r['arms']] for r in rows], dtype=int)
    encounters = np.array([r['encounter'] for r in rows])
    counts_by_point = dict(zip(points, bootstrap_totals(wins, encounters).T))
    probes = np.array([[a['probes'] for a in r['arms']] for r in rows])
    probes_by_point = dict(zip(points, probes.T))
    probe_totals = dict(zip(points, bootstrap_totals(probes, encounters).T))
    for price, backup in points:
        point = price, backup
        reference = (price, 'belief') if backup == 'stateless' else points[0]
        if backup in ('chance_lookahead', 'hysteresis'):
            reference = (price, 'correlated')
        if backup == 'correlated':
            reference = next(((price, selector) for selector in ('one_eval', 'legacy', 'belief')
                              if (price, selector) in arms_by_point), points[0])
        win_deltas = counts_by_point[point] - counts_by_point[reference]
        result = summarize_pair(arms_by_point[point], arms_by_point[reference], win_deltas)
        if backup in ('chance_lookahead', 'hysteresis'):
            probe_delta = probes_by_point[point] - probes_by_point[reference]
            net_totals = win_deltas - price * (probe_totals[point] - probe_totals[reference])
            result.update(mean_probe_delta=probe_delta.mean(),
                          net_win_rate_delta=result['win_rate_delta'] - price * probe_delta.mean(),
                          paired_net_bootstrap_95=np.quantile(net_totals / len(rows), [.025, .975]).tolist())
        yield result



if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    args = parser.parse_args()
    with args.results.open() as f:
        for result in summarize([json.loads(line) for line in f]):
            print(json.dumps(result))
