"""Fit E[cross-fitted top-4 regret | node features] with a quasi-Poisson log-link mean model.

    .venv/bin/python -m apps.thinking_eval.fit_regret iter003

Prints repeated 4-fold CV skill per feature set, the ThinkingHead increment, out-of-fold decile calibration,
and full-data coefficients of the value-only model (`log_regret_scale`, `regret_power` of the VOI selector).
"""
import argparse
from pathlib import Path

import numpy as np

from . import dataset

FEATURE_SETS = ('value', 'value+policy', 'value+policy+head')


def design(table, features):
    if features is None:
        return None
    v = np.clip(table['value'], 0, 1)
    columns = [np.ones(len(v)), np.log(v * (1 - v) + 1e-4)]
    if 'policy' in features:
        columns.append(np.log(1 - table['max_pi'] + 1e-3))
    if 'head' in features:
        columns.append(table['g160'])
    return np.column_stack(columns)


def fit_mean(x, y, ridge=1e-3):
    """Solve sum x (y - exp(x b)) = 0 by Newton on standardized columns; y may be negative."""
    center, scale = x[:, 1:].mean(0), x[:, 1:].std(0) + 1e-12
    z = np.column_stack([x[:, 0], (x[:, 1:] - center) / scale])
    b = np.r_[np.log(max(y.mean(), 1e-6)), np.zeros(z.shape[1] - 1)]
    penalty = ridge * np.diag(np.r_[0, np.ones(len(b) - 1)])
    for _ in range(100):
        mean = np.exp(np.clip(z @ b, -30, 5))
        step = np.linalg.solve(z.T @ (z * mean[:, None]) + penalty, z.T @ (y - mean) - penalty @ b)
        b += step
        if np.abs(step).max() < 1e-10:
            break
    slopes = b[1:] / scale
    return np.r_[b[0] - slopes @ center, slopes]


def predict(x, coefficients):
    return np.exp(np.clip(x @ coefficients, -30, 5))


def stratified_folds(sources, seed, k=4):
    rng = np.random.default_rng(seed)
    folds = np.empty(len(sources), int)
    for source in np.unique(sources):
        idx = np.flatnonzero(sources == source)
        folds[idx] = rng.permutation(len(idx)) % k
    return folds


def out_of_fold(table, y, features, seeds=10, k=4):
    x = design(table, features)
    out = np.empty((seeds, len(y)))
    for seed in range(seeds):
        folds = stratified_folds(table['source'], seed, k)
        for fold in range(k):
            train, test = folds != fold, folds == fold
            out[seed, test] = y[train].mean() if features is None else predict(x[test], fit_mean(x[train], y[train]))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('model', help='name of a materialized features/NAME.parquet')
    parser.add_argument('--dir', type=Path, default=dataset.VAL1500)
    args = parser.parse_args()
    table = dataset.load(args.dir, args.model)
    y = table['regret_x4']
    n = len(y)
    print(f'{args.model}: N={n}, mean regret_x4={y.mean():.4f}')

    baseline = ((y - out_of_fold(table, y, None))**2).mean(1)
    oof = {features: out_of_fold(table, y, features) for features in FEATURE_SETS}
    print('out-of-fold MSE skill vs a constant (10 x 4-fold, source-stratified):')
    for features, predictions in oof.items():
        skill = 1 - ((y - predictions)**2).mean(1) / baseline
        print(f'  {features:20s} {skill.mean():+.4f}  (seeds {skill.min():+.4f}..{skill.max():+.4f})')

    gain = ((y - oof['value'])**2 - (y - oof['value+policy+head'])**2).mean(0)
    draws = np.random.default_rng(3).integers(0, n, (4000, n))
    lo, hi = np.quantile(gain[draws].mean(1), [.025, .975])
    print(f'head + policy over value: MSE reduction {gain.mean():+.2e}, 95% CI [{lo:+.2e}, {hi:+.2e}]')

    predicted = oof['value'].mean(0)
    deciles = np.searchsorted(np.quantile(predicted, np.linspace(0, 1, 11)[1:-1]), predicted, side='right')
    print('out-of-fold deciles, value model (predicted -> realized):')
    print('  ' + ' '.join(f'{predicted[deciles == d].mean():.4f}->{y[deciles == d].mean():+.4f}' for d in range(10)))

    log_scale, power = fit_mean(design(table, 'value'), y)
    print(f'value model: log_regret_scale={log_scale:.3f}, regret_power={power:.3f}')


if __name__ == '__main__':
    main()
