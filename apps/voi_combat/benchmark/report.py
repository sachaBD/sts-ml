"""Summarize paired fight results; resample starts within each encounter."""
import argparse
from collections import Counter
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
            or any(b not in ('belief', 'stateless', 'one_eval', 'correlated', 'legacy') for _, b in points)
            or any(b == 'stateless' and (p, 'belief') not in points for p, b in points)
            or any([arm_key(a) for a in r['arms']] != points for r in rows)):
        raise ValueError('unpaired operating points')
    return points


def bootstrap_win_counts(wins, encounters, *, draws=4000, seed=120):
    """Resample paired outcomes within each encounter, using the same starts for every arm."""
    rng = np.random.default_rng(seed)
    counts = np.zeros((draws, wins.shape[1]))
    for encounter in np.unique(encounters):
        outcomes = wins[encounters == encounter]
        indices = rng.integers(len(outcomes), size=(draws, len(outcomes)))
        counts += outcomes[indices].sum(axis=1)
    return counts


def arm_diagnostics(arms, reference_policy):
    """Include optional diagnostics without requiring them in older journals."""
    diagnostics = {}
    if 'selector' in arms[0]:
        diagnostics['selector'] = arms[0]['selector']
    for key in ('decisions_per_turn', 'probes_per_turn'):
        if all(key in a for a in arms):
            counts = Counter(n for a in arms for n in a[key])
            diagnostics[f'{key}_histogram'] = dict(sorted(counts.items()))
    if 'gpu_requests' in arms[0]:
        diagnostics['mean_gpu_requests'] = np.mean([a['gpu_requests'] for a in arms])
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
    counts = bootstrap_win_counts(wins, np.array([r['encounter'] for r in rows]))
    counts_by_point = dict(zip(points, counts.T))
    for price, backup in points:
        point = price, backup
        reference = (price, 'belief') if backup == 'stateless' else points[0]
        if backup == 'correlated':
            reference = next(((price, selector) for selector in ('one_eval', 'legacy', 'belief')
                              if (price, selector) in arms_by_point), points[0])
        yield summarize_pair(arms_by_point[point], arms_by_point[reference],
                             counts_by_point[point] - counts_by_point[reference])


def single_arms(rows):
    by_fight = {row['fight_id']: (row['encounter'], row['arms']) for row in rows}
    if (not rows or len(by_fight) != len(rows) or any(len(arms) != 1 for _, arms in by_fight.values())
            or len({arm_key(arms[0]) for _, arms in by_fight.values()}) != 1):
        raise ValueError('expected distinct fights at one operating point')
    return {fight_id: (encounter, arms[0]) for fight_id, (encounter, arms) in by_fight.items()}


def summarize_single(rows, reference_rows=None):
    current = single_arms(rows)
    reference = current if reference_rows is None else single_arms(reference_rows)
    if current.keys() != reference.keys() or any(current[k][0] != reference[k][0] for k in current):
        raise ValueError('expected identical fight IDs and encounters')
    encounters, arms = zip(*current.values())
    baseline = [reference[k][1] for k in current]
    wins = np.array([[a['win'], b['win']] for a, b in zip(arms, baseline)], dtype=int)
    counts = bootstrap_win_counts(wins, np.array(encounters))
    result = summarize_pair(arms, baseline, counts[:, 0] - counts[:, 1])
    if reference_rows is None:
        for key in ('reference', 'win_rate_delta', 'paired_bootstrap_95', 'mean_request_delta'):
            del result[key]
    else:
        result['reference_price'] = baseline[0]['price']
    return result


def read_journal(path):
    with path.open() as f:
        return [json.loads(line) for line in f]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    parser.add_argument('--reference', type=Path, help='saved single-point baseline journal')
    args = parser.parse_args()
    rows = read_journal(args.results)
    if args.reference or (rows and len(rows[0]['arms']) == 1):
        reference = read_journal(args.reference) if args.reference else None
        print(json.dumps(summarize_single(rows, reference)))
    else:
        for result in summarize(rows):
            print(json.dumps(result))
