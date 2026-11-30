"""Collect and fit VOI uncertainties from forced moves and greedy continuation outcomes."""
import argparse
from dataclasses import asdict
from itertools import combinations, count, islice
import json
from pathlib import Path
from random import Random
import subprocess

import numpy as np

from agents.combat.player.play import gpu_environment
from agents.combat.search.voi.estimation import ObservationModel, unresolved_prior
from agents.combat.search.voi.priors import DEFAULT_SHORTLIST, shortlist_policy
from agents.combat.search.voi.tree_estimates import EstimateConfig, action_value_prior
from agents.combat.search.voi.tree_observations import start_tree

from .benchmark import decide
from .client import exchange


def grade_action(proc, action, first_world, worlds, rollouts, rng):
    grades = []
    for world in range(first_world, first_world + worlds):
        probe = exchange(proc, {'step': dict(node=0, action=action, world=world)})
        if probe['terminal']:
            wins = [int(probe['value']) * rollouts] * 2
        else:
            wins = [exchange(proc, {'grade': dict(slot=probe['slot'], rollouts=rollouts,
                                                 seed=rng.getrandbits(64))})['wins'] for _ in range(2)]
        grades.append(dict(world=world, terminal=probe['terminal'], nn=probe['value'], wins=wins))
        if not probe['chance']:
            break
    return grades


def collect_fight(proc, start, *, worlds, rollouts, stride, rng, price, cap):
    root = exchange(proc, start)
    phase = rng.randrange(stride)
    for decision in count():
        if 'win' in root:
            return
        order, _, logits, _ = shortlist_policy(root['logits'], DEFAULT_SHORTLIST)
        if decision % stride == phase:
            yield dict(decision=decision, value=root['value'], rollouts=rollouts,
                       actions=[dict(action=int(action), gap=float(logit - logits[0]),
                                     worlds=grade_action(proc, int(action), i * worlds, worlds, rollouts, rng))
                                for i, (action, logit) in enumerate(zip(order, logits, strict=True))])
        move = int(order[0]) if price is None else decide(
            proc, start_tree(root, sim_ref=0), price, cap, EstimateConfig(), ()).move
        root = exchange(proc, {'play': move})


def collect(args):
    env = gpu_environment() if args.gpu else None
    if env is not None and Path('/usr/lib/wsl/lib').is_dir():
        env['LD_LIBRARY_PATH'] += ':/usr/lib/wsl/lib'
    rng = Random(args.seed)
    command = [args.bridge, args.model, *(['--gpu'] if args.gpu else [])]
    with args.starts.open() as source:
        starts = [json.loads(line) for line in islice(source, args.limit)]
    if not starts or len({row['fight_id'] for row in starts}) != len(starts):
        raise ValueError('expected nonempty starts with distinct fight IDs')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x') as out, subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env) as proc:
        try:
            for row in starts:
                for grades in collect_fight(proc, row['start'], worlds=args.worlds, rollouts=args.rollouts,
                                            stride=args.stride, rng=rng, price=args.price, cap=args.cap):
                    print(json.dumps(dict(fight_id=row['fight_id'], encounter=row['start']['encounter'],
                                          **grades), allow_nan=False), file=out, flush=True)
        except BaseException:
            proc.terminate()
            raise
        finally:
            proc.stdin.close()
        if proc.wait():
            raise RuntimeError('bridge failed')


def rollout_grades(node, worlds):
    return np.array([world['wins'] for world in worlds], dtype=float) / node['rollouts']


def fit_model(rows, grade_pair=rollout_grades):
    """Use cross-products of reference grades to remove independent sampling variance."""
    nodes = []
    world_var, nn_mse = [], []
    for node in rows:
        actions = []
        for action in node['actions']:
            worlds = action['worlds']
            grades = grade_pair(node, worlds)
            a, b = grades.T
            sampling_var = 0.
            if len(worlds) > 1:
                covariance = float((a - a.mean()) @ (b - b.mean()) / (len(worlds) - 1))
                world_var.append(covariance)
                sampling_var = covariance / len(worlds)
            for world, (x, y) in zip(worlds, grades, strict=True):
                if not world['terminal']:
                    nn_mse.append((world['nn'] - x) * (world['nn'] - y))
            actions.append((action['gap'], grades.mean(axis=0), sampling_var))
        nodes.append((node['value'], actions))

    def anchor(value, gap, scale):
        return unresolved_prior(action_value_prior(value, gap, scale))

    if not world_var or not nn_mse or not any(gap < 0 for _, actions in nodes for gap, _, _ in actions):
        raise ValueError('fit needs repeated chance worlds, nonterminal probes, and distinct sibling logits')
    # Linear least squares on within-node gaps, before probability clipping.
    gap_products = gap_squares = 0.
    for _, actions in nodes:
        for (g1, y1, _), (g2, y2, _) in combinations(actions, 2):
            gap_products += (g1 - g2) * (y1 - y2).mean()
            gap_squares += (g1 - g2) ** 2
    prior_scale = max(0., float(gap_products / gap_squares))

    shared, total, bias = [], [], []
    for value, actions in nodes:
        errors = [grade - anchor(value, gap, prior_scale) for gap, grade, _ in actions]
        bias.extend(error.mean() for error in errors)
        shared.extend((a[0] * b[1] + a[1] * b[0]) / 2 for a, b in combinations(errors, 2))
        total.extend(a * b - action[2] for (a, b), action in zip(errors, actions, strict=True))
    variances = dict(shared_sd=float(np.mean(shared)), fixed_action_sd=float(np.mean(total) - np.mean(shared)),
                     nn_sd=float(np.mean(nn_mse)), world_sd=float(np.mean(world_var)))
    model = ObservationModel(**{key: max(var, 1e-8) ** .5 for key, var in variances.items()})
    diagnostics = dict(fights=len({row['fight_id'] for row in rows}), nodes=len(nodes),
                       sibling_pairs=len(shared), stochastic_actions=len(world_var), nonterminal_worlds=len(nn_mse),
                       mean_anchor_error=float(np.mean(bias)), raw_variances=variances)
    return dict(prior_scale=prior_scale, **asdict(model)), diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest='command', required=True)
    collector = subparsers.add_parser('collect')
    for name in ('bridge', 'model', 'starts', 'out'):
        collector.add_argument('--' + name, type=Path, required=True)
    collector.add_argument('--gpu', action='store_true')
    collector.add_argument('--limit', type=int)
    collector.add_argument('--worlds', type=int, default=4)
    collector.add_argument('--rollouts', type=int, default=8, help='rollouts in each of two independent grades')
    collector.add_argument('--stride', type=int, default=4)
    collector.add_argument('--seed', type=int, default=0)
    collector.add_argument('--price', type=float, help='visit VOI positions instead of greedy positions')
    collector.add_argument('--cap', type=int, default=12)
    fitter = subparsers.add_parser('fit')
    fitter.add_argument('grades', type=Path, nargs='+')
    fitter.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'collect':
        if (min(args.rollouts, args.stride) < 1 or args.worlds < 2 or args.cap < 0
                or args.limit is not None and args.limit < 1
                or args.price is not None and (not np.isfinite(args.price) or args.price < 0)):
            parser.error('invalid sampling counts, probe price, or cap')
        collect(args)
    else:
        rows = []
        for journal in args.grades:
            with journal.open() as source:
                rows.extend(json.loads(line) for line in source)
        model, diagnostics = fit_model(rows)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open('x') as out:
            print(json.dumps(model, indent=2, allow_nan=False), file=out)
        print(json.dumps(diagnostics, allow_nan=False))


if __name__ == '__main__':
    main()
