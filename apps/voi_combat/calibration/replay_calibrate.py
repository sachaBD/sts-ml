"""Sample a completed replay shard and fit batched continuation-search grades."""
import argparse
from collections import defaultdict
from dataclasses import asdict
from itertools import combinations
import json
import mmap
from pathlib import Path
from random import Random

import numpy as np

from agents.combat.nn.training.replay import SAMPLE_FORMAT, STATE_HEADER, index, record_format

from agents.combat.search.voi.estimation import ObservationModel, unresolved_prior
from agents.combat.search.voi.tree_estimates import action_value_prior


def read_rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def sample(shard, out, per_boss, simulations, seed):
    if record_format(shard) != SAMPLE_FORMAT:
        raise ValueError('grading requires replay records containing simulator states')
    by_deck = index(shard)
    starts = {row['fight_id']: row['state']['encounter'] for row in read_rows(shard.parent / 'starts.jsonl')}
    groups = defaultdict(lambda: defaultdict(list))
    for game in read_rows(shard.parent / 'results.jsonl'):
        span = game['sample_range']
        if span['file'] != shard.name or not game['decisions']:
            continue
        fight_id = game['fight_id']
        deck = fight_id.split(':')[-2]
        offsets = by_deck[deck]
        begin, end = np.searchsorted(offsets, [span['begin'], span['end']])
        if end - begin != game['decisions']:
            raise ValueError(f'replay index does not match {fight_id}')
        groups[starts[fight_id]][deck].append((fight_id, offsets[begin:end]))

    rng = Random(seed)
    out.mkdir(parents=True, exist_ok=False)
    jobs = []
    used_decks = set()
    with shard.open('rb') as source, mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ) as replay, \
            (out / 'states.bin').open('xb') as packed:
        for boss, decks in sorted(groups.items()):
            candidates = sorted(decks)
            rng.shuffle(candidates)
            count = 0
            for deck in candidates:
                if deck in used_decks:
                    continue
                eligible = []
                for fight_id, offsets in decks[deck]:
                    for offset in map(int, offsets):
                        codec, size, actions, *_ = STATE_HEADER.unpack_from(replay, offset)
                        if actions >= 2:
                            eligible.append((fight_id, offset, codec, size))
                if not eligible:
                    continue
                fight_id, offset, codec, size = rng.choice(eligible)
                location = packed.tell()
                start = offset + STATE_HEADER.size
                if not size or start + size > len(replay):
                    raise ValueError('invalid packed state bounds')
                packed.write(replay[start:start + size])
                row = dict(fight_id=fight_id, deck=deck, encounter=boss, codec=codec, offset=location,
                           bytes=size, replay_offset=offset, seed=rng.getrandbits(64), simulations=simulations,
                           split='check' if count < per_boss // 5 else 'fit')
                jobs.append(row)
                used_decks.add(deck)
                count += 1
                if count == per_boss:
                    break
            if count != per_boss:
                raise ValueError(f'encounter {boss}: only {count} eligible unique decks')
    rng.shuffle(jobs)
    with (out / 'jobs.jsonl').open('x') as manifest:
        for row in jobs:
            print(json.dumps(row), file=manifest)


def fit_model(rows):
    """Use cross-products of reference grades to remove independent sampling variance."""
    nodes = []
    world_var, nn_mse = [], []
    for node in rows:
        actions = []
        for action in node['actions']:
            worlds = action['worlds']
            grades = np.array([world['continuation'] for world in worlds], dtype=float)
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
    modes = parser.add_subparsers(dest='mode', required=True)
    sampler = modes.add_parser('sample')
    sampler.add_argument('shard', type=Path)
    sampler.add_argument('out', type=Path)
    sampler.add_argument('--per-boss', type=int, default=100)
    sampler.add_argument('--simulations', type=int, default=64)
    sampler.add_argument('--seed', type=int, default=20261130)
    fitter = modes.add_parser('fit')
    fitter.add_argument('panel', type=Path)
    fitter.add_argument('out', type=Path)
    fitter.add_argument('--split', choices=('fit', 'check'), default='fit')
    fitter.add_argument('--simulations', type=int, default=64)
    args = parser.parse_args()
    if args.simulations < 1:
        parser.error('simulations must be positive')
    if args.mode == 'sample':
        if args.per_boss < 5:
            parser.error('require at least five states per boss')
        sample(args.shard, args.out, args.per_boss, args.simulations, args.seed)
    else:
        def selected(path):
            return [row for row in read_rows(path)
                    if row['split'] == args.split and row['simulations'] == args.simulations]

        rows = selected(args.panel / 'grades.jsonl')
        expected = selected(args.panel / 'jobs.jsonl')
        def key(row):
            return row['offset'], row['fight_id'], row['seed']

        if len({key(row) for row in rows}) != len(rows) or sorted(map(key, rows)) != sorted(map(key, expected)):
            parser.error('selected grades do not match the job manifest')
        model, diagnostics = fit_model(rows)
        with args.out.open('x') as out:
            print(json.dumps(model, indent=2, allow_nan=False), file=out)
        print(json.dumps(diagnostics, allow_nan=False))


if __name__ == '__main__':
    main()
