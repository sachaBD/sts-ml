"""Offline paired counterfactual fork-and-grade trainer for RowScorer.

Force row e first, then grade the selected root move:
  y_imm = grade(a_after_1) - grade(a_stop) - voi_1(e)
  y_cont = grade(a_final) - grade(a_after_1) - price * extra_evals
The fixed immediate-only continuation policy can buy any frontier row or STOP,
with at most B - 1 extra evals. Native grades are successor-value proxies,
not fight outcomes.
"""
import argparse
from functools import partial
from itertools import islice
import json
from pathlib import Path
from statistics import mean
import subprocess

import numpy as np

from agents.combat.search.voi_gym.scorer import (
    DEFAULT_SCORER, RowScorer, extract_row_features, fit_ridge_head,
)
from agents.combat.search.voi_gym.table import DecisionTable
from apps.voi_combat.benchmark import exchange

from .record_combat import action_labels
from .session import Session, eval_duel_move


def _continuation_target(fork, budget, price, execute_step, grade_move, grade_after_first):
    extra = 0
    for remaining in range(budget - 1, 0, -1):
        step = fork.select(price, remaining)
        if step is None:
            break
        execute_step(fork, step)
        extra += 1
    if extra == 0:
        return 0.
    return grade_move(fork.best_move()) - grade_after_first - price * extra


def collect_duel_states(seeds, max_prefix=7, rng_seed=0):
    rng = np.random.default_rng(rng_seed)
    snapshots = []
    for seed in seeds:
        sess = Session(seed=int(seed), budget=max_prefix, price=0.)
        for k in range(max_prefix):
            frontier = sess.decision.tree.frontier()
            if not frontier or len(sess.decision.actions) <= 1:
                break
            if k in (0, 1, 2, 4, 6) or rng.random() < .5:
                snapshots.append((sess, sess.decision.clone()))
            if rng.random() < .35:
                chosen = frontier[int(rng.integers(len(frontier)))]
            else:
                chosen = sess.decision.select(0.0005, max_prefix - k)
                if chosen is None:
                    chosen = frontier[int(rng.integers(len(frontier)))]
            sess.execute_step(sess.decision, chosen)
    return snapshots


def evaluate_duel(scorer, seeds=range(128), budget=12, prices=(.003, .001, .0005)):
    reports = []
    for lam in prices:
        gains, nets, steps = [], [], []
        for seed in seeds:
            s = Session(seed=int(seed), budget=budget, price=lam, scorer=scorer)
            while s.step() is not None:
                pass
            g = s.grade()
            raw_gain = g['search'] - g['no_search']
            gains.append(raw_gain)
            nets.append(raw_gain - lam * s.spent)
            steps.append(s.spent)
        reports.append(dict(
            price=lam, mean_steps=mean(steps),
            paired_gain=mean(gains), net_utility=mean(nets),
        ))
    return reports


def fit_duel_scorer(train_seeds=range(1000, 1512), rng_seed=0):
    seeds = list(train_seeds)
    split = max(1, int(.8 * len(seeds)))
    fit_seeds, val_seeds = seeds[:split], seeds[split:]

    snapshots = collect_duel_states(fit_seeds, max_prefix=7, rng_seed=rng_seed)
    rng = np.random.default_rng(rng_seed + 1)

    x_imm_parts, y_imm_parts = [], []
    staged = []
    for sess, table in snapshots:
        base_rows = table.candidates(price=0.001, remaining=1)
        if not base_rows:
            continue
        x_imm, _ = extract_row_features(table.tree, table.belief.mean, base_rows, 1, 0.001)
        grade_move = partial(eval_duel_move, sess.game)
        g_stop = grade_move(table.best_move())
        after_1_tables = {}
        y_imm = np.zeros(len(base_rows), dtype=float)
        for i, row in enumerate(base_rows):
            fork = table.clone()
            step = fork.step_by_key(row['id'])
            sess.execute_step(fork, step)
            g_1 = grade_move(fork.best_move())
            y_imm[i] = (g_1 - g_stop) - float(row['voi_1'])
            after_1_tables[row['id']] = fork, g_1
        x_imm_parts.append(x_imm)
        y_imm_parts.append(y_imm)
        staged.append((sess, table, after_1_tables))

    x_imm_all = np.vstack(x_imm_parts)
    y_imm_all = np.concatenate(y_imm_parts)

    def val_net(sc):
        return mean(r['net_utility'] for r in evaluate_duel(sc, val_seeds))

    best_imm, best_imm_score = None, val_net(DEFAULT_SCORER)
    for alpha in (.1, .5, 2.0, 10.0):
        cand = fit_ridge_head(x_imm_all, y_imm_all, alpha=alpha)
        sc = val_net(RowScorer(imm_head=cand, cont_head=None))
        if sc > best_imm_score:
            best_imm_score, best_imm = sc, cand

    cont_policy = RowScorer(imm_head=best_imm, cont_head=None)

    x_cont_parts, y_cont_parts = [], []
    budgets = (2, 4, 8, 12)
    prices = (.0005, .001, .003)
    for sess, table, after_1_tables in staged:
        b = int(budgets[int(rng.integers(len(budgets)))])
        lam = float(prices[int(rng.integers(len(prices)))])
        rows_b = table.candidates(price=lam, remaining=b)
        _, x_cont = extract_row_features(table.tree, table.belief.mean, rows_b, b, lam)
        grade_move = partial(eval_duel_move, sess.game)
        y_cont = np.zeros(len(rows_b), dtype=float)
        for i, row in enumerate(rows_b):
            fork_1, g_1 = after_1_tables[row['id']]
            y_cont[i] = _continuation_target(
                fork_1.clone(scorer=cont_policy), b, lam, sess.execute_step, grade_move, g_1)
        x_cont_parts.append(x_cont)
        y_cont_parts.append(y_cont)

    x_cont_all = np.vstack(x_cont_parts)
    y_cont_all = np.concatenate(y_cont_parts)

    best_scorer, best_score = cont_policy, best_imm_score
    for alpha in (.1, .5, 2.0, 10.0):
        cand_cont = fit_ridge_head(x_cont_all, y_cont_all, alpha=alpha)
        cand_scorer = RowScorer(imm_head=best_imm, cont_head=cand_cont)
        sc = val_net(cand_scorer)
        if sc > best_score:
            best_score, best_scorer = sc, cand_scorer
    return best_scorer


def _step_sts_table(proc, table, step):
    parent_slot = int(table.tree.nodes[step.node_id].sim_ref)
    res = exchange(proc, {'step': {'node': parent_slot, 'action': step.action_idx, 'world': step.world}})
    labels = action_labels(res.get('actions', ()))
    table.observe_step(
        step, value=res['value'], chance=res['chance'], turn=res['turn'],
        actions=labels, logits=res.get('logits', ()), thinking=res.get('thinking', ()),
        state_key=res.get('key'), sim_ref=res['slot'], terminal=res['terminal'],
    )


def _sts_successor_value_proxy(proc, move_idx, *, cache, grade_worlds=(8, 9, 10, 11)):
    """One root action plus forced actions: terminal outcome or successor NN value."""
    if move_idx in cache:
        return cache[move_idx]
    vals = []
    for w in grade_worlds:
        res = exchange(proc, {'step': {'node': 0, 'action': int(move_idx), 'world': int(w)}})
        vals.append(float(res['value']))
        if not res['chance']:
            break
    score = sum(vals) / len(vals)
    cache[move_idx] = score
    return score


def fit_sts_scorer(bridge, model, starts_path, limit=3, alpha_imm=1.0, alpha_cont=2.0, rng_seed=0):
    rng = np.random.default_rng(rng_seed)
    x_imm_parts, y_imm_parts = [], []
    x_cont_parts, y_cont_parts = [], []
    budgets = (2, 4, 8, 12)
    prices = (.0004, .001, .002)

    with starts_path.open() as f:
        rows = [json.loads(line) for line in islice(f, limit)]

    imm_head = None
    for stage in (1, 2):
        imm_scorer = DEFAULT_SCORER if stage == 1 else RowScorer(imm_head=imm_head, cont_head=None)
        with subprocess.Popen([bridge, model, '--trace'], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, text=True) as proc:
            try:
                for row in rows:
                    root = exchange(proc, row['start'])
                    while 'win' not in root:
                        labels = action_labels(root['actions'])
                        base_table = DecisionTable(dict(root, actions=labels), sim_ref=0, scorer=imm_scorer)
                        if len(base_table.actions) > 1:
                            execute_step = partial(_step_sts_table, proc)
                            grade_move = partial(_sts_successor_value_proxy, proc, cache={})
                            prefix_len = int(rng.choice((0, 1, 2, 4)))
                            for _ in range(prefix_len):
                                fr = base_table.tree.frontier()
                                if not fr:
                                    break
                                chosen = (base_table.select(.0005, 8)
                                          if rng.random() < .65 else fr[int(rng.integers(len(fr)))])
                                if chosen is None:
                                    chosen = fr[int(rng.integers(len(fr)))]
                                execute_step(base_table, chosen)

                            cand_1 = base_table.candidates(price=.0005, remaining=1)
                            if cand_1:
                                if stage == 1:
                                    g_stop = grade_move(base_table.best_move())
                                    x_imm, _ = extract_row_features(
                                        base_table.tree, base_table.belief.mean, cand_1, 1, .0005)
                                    y_imm = np.zeros(len(cand_1), dtype=float)
                                    for i, r in enumerate(cand_1):
                                        fork = base_table.clone()
                                        execute_step(fork, fork.step_by_key(r['id']))
                                        g_1 = grade_move(fork.best_move())
                                        y_imm[i] = (g_1 - g_stop) - float(r['voi_1'])
                                    x_imm_parts.append(x_imm)
                                    y_imm_parts.append(y_imm)
                                else:
                                    b = int(budgets[int(rng.integers(len(budgets)))])
                                    lam = float(prices[int(rng.integers(len(prices)))])
                                    cand_b = base_table.candidates(price=lam, remaining=b)
                                    _, x_cont = extract_row_features(
                                        base_table.tree, base_table.belief.mean, cand_b, b, lam)
                                    y_cont = np.zeros(len(cand_b), dtype=float)
                                    for i, r in enumerate(cand_b):
                                        fork = base_table.clone(scorer=imm_scorer)
                                        execute_step(fork, fork.step_by_key(r['id']))
                                        g_1 = grade_move(fork.best_move())
                                        y_cont[i] = _continuation_target(
                                            fork, b, lam, execute_step, grade_move, g_1)
                                    x_cont_parts.append(x_cont)
                                    y_cont_parts.append(y_cont)

                        root = exchange(proc, {'play': int(base_table.best_move())})
            finally:
                proc.stdin.close()
            if proc.wait():
                raise RuntimeError('bridge failed')
        if stage == 1:
            imm_head = fit_ridge_head(np.vstack(x_imm_parts), np.concatenate(y_imm_parts), alpha=alpha_imm)

    cont_head = fit_ridge_head(np.vstack(x_cont_parts), np.concatenate(y_cont_parts), alpha=alpha_cont)
    return RowScorer(imm_head=imm_head, cont_head=cont_head)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=('duel', 'sts'), default='duel')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--train-seeds', type=int, default=512)
    p.add_argument('--eval-seeds', type=int, default=128)
    p.add_argument('--bridge', type=Path)
    p.add_argument('--model', type=Path)
    p.add_argument('--starts', type=Path)
    p.add_argument('--limit', type=int, default=3)
    p.add_argument('--alpha-imm', type=float, default=1.0)
    p.add_argument('--alpha-cont', type=float, default=2.0)
    args = p.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.mode == 'duel':
        scorer = fit_duel_scorer(range(1000, 1000 + args.train_seeds))
        scorer.save(args.out)
        cold = evaluate_duel(DEFAULT_SCORER, range(args.eval_seeds))
        fitted = evaluate_duel(scorer, range(args.eval_seeds))
        print(json.dumps({'cold': cold, 'fitted': fitted}, indent=2))
    else:
        if not (args.bridge and args.model and args.starts):
            p.error('--mode sts requires --bridge, --model, and --starts')
        scorer = fit_sts_scorer(args.bridge, args.model, args.starts, args.limit, args.alpha_imm, args.alpha_cont)
        scorer.save(args.out)
        print(json.dumps({'saved': str(args.out), 'version': scorer.to_dict()['version'],
                          'target': 'one_step_successor_value_proxy'}))


if __name__ == '__main__':
    main()
