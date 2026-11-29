"""Flat per-position table joining ThinkingHead outputs to two-draw search regret.

    from apps.thinking_eval import dataset
    t = dataset.load(ARCHIVE, 'iter003')      # dict[str, np.ndarray], one row per position
    t['g160'], t['regret_b'], t['holdout']

`materialize` scores an exported model once and saves `ARCHIVE/features/NAME.parquet`; `load` then
needs no simulator build. Column meanings are in `COLUMNS`.
"""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .eval import BUDGETS, evaluate_export, extract_targets, load_collected, load_positions

VAL1500 = Path(__file__).resolve().parents[2] / 'runs/schema=thinking_eval_v1/date=2026-11-27/id=val1500-iter3-iter4'

COLUMNS = {
    'fight_id': 'fight identifier', 'deck': 'source deck (group key for splits)', 'source': 'start panel',
    'turn': 'combat turn of the sampled decision', 'n_actions': 'legal actions at the position',
    'fight_won': 'greedy prior won the fight',
    'regret_a': 'deep Gumbel draw A: best q - prior q (min visited q if prior unvisited)',
    'regret_b': 'same on the independent draw B', 'ref_changed': 'draw A commits a non-prior move',
    'ref_requests': 'draw A network requests',
    'regret_x4': 'cross-fitted top-4-prior regret: pick the best shortlisted move on one draw, score it minus the '
                 'prior on the other, averaged over both directions (no max bias; can be negative)',
    **{f'h1_{b}': f'Horizon commit at {b} evals: mean 1-turn graded gain over the prior (draws A, B)' for b in BUDGETS},
    **{f'end_{b}': f'Horizon commit at {b} evals: mean fight-outcome gain over the prior (draws A, B)' for b in BUDGETS},
    **{f'changed_{b}': f'Horizon commit at {b} evals differs from the prior' for b in BUDGETS},
    **{f'evals_{b}': f'Horizon non-root evals spent at the {b}-eval checkpoint' for b in BUDGETS},
    'value': 'model value at the position', 'max_pi': 'model top legal policy probability',
    'entropy': 'model legal policy entropy (nats)', 'gap12': 'model top-2 legal logit gap',
    **{f'logit{k}': f'model {k}-th largest legal logit (NaN if fewer actions)' for k in range(1, 5)},
    **{f'g{b}': f'model ThinkingHead output for {b} evals' for b in BUDGETS},
    'holdout': 'deterministic 1/4 of decks (sha256 of deck)',
}


def _deck(fight_id):
    parts = fight_id.split(':')
    return parts[1] if len(parts) > 2 else fight_id


def cross_fitted_regret(row, shortlist=4):
    """Score each draw's best shortlisted move on the other draw, so selection noise cannot inflate the gain."""
    draws = [{e['bits']: e for e in d['edges']} for d in row['draws']]
    short = sorted(row['draws'][0]['edges'], key=lambda e: -e['logit'])[:shortlist]
    prior = short[0]['bits']

    def q(draw, bits):
        e = draw[bits]
        return e['q'] if e['visits'] > 0 and e['q'] is not None else None

    gains = []
    for pick, score in ((draws[0], draws[1]), (draws[1], draws[0])):
        visited = [e['bits'] for e in short if q(pick, e['bits']) is not None]
        best = max(visited, key=lambda bits: q(pick, bits))
        if q(score, best) is not None and q(score, prior) is not None:
            gains.append(q(score, best) - q(score, prior))
    return float(np.mean(gains)) if gains else float('nan')


def _labels(rows):
    targets = extract_targets(rows)
    out = dict(
        fight_id=np.array([r['fight_id'] for r in rows]),
        deck=np.array([_deck(r['fight_id']) for r in rows]),
        source=np.array([r.get('source', '') for r in rows]),
        turn=np.array([r['turn'] for r in rows]),
        n_actions=np.array([len(r['draws'][0]['edges']) for r in rows]),
        fight_won=np.array([r['fight_won'] for r in rows]),
        regret_a=targets['vos_a'], regret_b=targets['vos_b'], ref_changed=targets['disagree_ref'],
        ref_requests=np.array([r['draws'][0]['network_requests'] for r in rows]),
        regret_x4=np.array([cross_fitted_regret(r) for r in rows]),
    )
    if targets['has_probe']:
        for k, b in enumerate(BUDGETS):
            out[f'h1_{b}'] = (targets['h1_a'][:, k] + targets['h1_b'][:, k]) / 2
            out[f'end_{b}'] = (targets['end_a'][:, k] + targets['end_b'][:, k]) / 2
            out[f'changed_{b}'] = targets['probe_disagree'][:, k]
            out[f'evals_{b}'] = targets['probe_evals'][:, k]
    out['holdout'] = np.array([int(hashlib.sha256(d.encode()).hexdigest(), 16) % 4 == 0 for d in out['deck']])
    return out


def materialize(archive, model_dir, name):
    """Score `model_dir` on the archive's packed states; needs a bridge matching the archive codec."""
    path = Path(archive) / 'features' / f'{name}.parquet'
    if path.exists():
        raise FileExistsError(path)
    rows, states, orders = load_collected(archive)
    ev = evaluate_export(Path(model_dir), states, orders)
    columns = dict(fight_id=np.array([r['fight_id'] for r in rows]), value=ev['value'], max_pi=ev['max_pi'],
                   entropy=ev['entropy'], gap12=ev['gap12'],
                   **{f'logit{k + 1}': ev['top_logits'][:, k] for k in range(4)},
                   **{f'g{b}': ev['thinking'][:, k] for k, b in enumerate(BUDGETS)})
    path.parent.mkdir(exist_ok=True)
    pq.write_table(pa.table(columns), path)
    return path


def load(archive=VAL1500, name=None):
    """Labels for every multi-action position, plus `name`'s materialized model columns."""
    rows = load_positions(archive)
    table = _labels(rows)
    if name is not None:
        features = pq.read_table(Path(archive) / 'features' / f'{name}.parquet', partitioning=None).to_pydict()
        if features['fight_id'] != table['fight_id'].tolist():
            raise ValueError(f'{name}: features do not match the archive positions')
        table.update({k: np.asarray(v) for k, v in features.items() if k != 'fight_id'})
    return table


def main():
    parser = argparse.ArgumentParser(description='Materialize model outputs for a regret archive.')
    parser.add_argument('--dir', type=Path, default=VAL1500)
    parser.add_argument('model', help='NAME=EXPORTED_MODEL_DIR')
    args = parser.parse_args()
    name, model_dir = args.model.split('=', 1)
    print(materialize(args.dir, model_dir, name))


if __name__ == '__main__':
    main()
