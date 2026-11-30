"""Sample a completed replay shard and fit batched continuation-search grades."""
import argparse
from collections import defaultdict
import json
import mmap
from pathlib import Path
from random import Random

import numpy as np

from agents.combat.nn.training.replay import SAMPLE_FORMAT, STATE_HEADER, index, record_format

from .calibrate import fit_model

FIT_SIMULATIONS = 64
AUDIT_SIMULATIONS = 256


def read_rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def sample(shard, out, per_boss, audit_per_boss, seed):
    if record_format(shard) != SAMPLE_FORMAT:
        raise ValueError('grading requires replay records containing simulator states')
    by_deck = index(shard)
    starts = {row['fight_id']: row['start']['encounter'] for row in read_rows(shard.parent / 'starts.jsonl')}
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
                           bytes=size, replay_offset=offset, seed=rng.getrandbits(64), simulations=FIT_SIMULATIONS,
                           split='check' if count < per_boss // 5 else 'fit')
                jobs.append((row, count < audit_per_boss))
                used_decks.add(deck)
                count += 1
                if count == per_boss:
                    break
            if count != per_boss:
                raise ValueError(f'encounter {boss}: only {count} eligible unique decks')
    rng.shuffle(jobs)
    with (out / 'jobs.jsonl').open('x') as manifest:
        for row, audit in jobs:
            print(json.dumps(row), file=manifest)
            if audit:
                print(json.dumps(dict(row, simulations=AUDIT_SIMULATIONS)), file=manifest)


def search_grades(_node, worlds):
    return np.array([world['continuation'] for world in worlds], dtype=float)


def summarize(pilot):
    rows = read_rows(pilot / 'grades.jsonl')
    jobs = read_rows(pilot / 'jobs.jsonl')
    def key(row):
        return row['offset'], row['simulations']
    by_key = {key(row): row for row in rows}
    if len(by_key) != len(rows) or set(by_key) != {key(job) for job in jobs}:
        raise ValueError('grade journal does not match pilot manifest')
    reports = {}
    for split in ('fit', 'check'):
        subset = [row for row in rows if row['simulations'] == FIT_SIMULATIONS and row['split'] == split]
        model, diagnostics = fit_model(subset, search_grades)
        with (pilot / f'{split}-model.json').open('x') as out:
            print(json.dumps(model, indent=2, allow_nan=False), file=out)
        reports[split] = dict(model=model, diagnostics=diagnostics)
    fast, deep, rank_agreement, gap_changes, regret = [], [], [], [], []
    for row in rows:
        if row['simulations'] != AUDIT_SIMULATIONS:
            continue
        shallow = by_key[row['offset'], FIT_SIMULATIONS]
        fast_actions, deep_actions = [], []
        for a, b in zip(shallow['actions'], row['actions'], strict=True):
            if a['action'] != b['action']:
                raise ValueError('budget audit changed the forced action')
            fast_actions.append(np.mean([x['continuation'] for x in a['worlds']]))
            deep_actions.append(np.mean([y['continuation'] for y in b['worlds']]))
            for x, y in zip(a['worlds'], b['worlds'], strict=True):
                if not x['terminal']:
                    fast.append(x['continuation'])
                    deep.append(y['continuation'])
        fast_best = np.argmax(fast_actions)
        rank_agreement.append(fast_best == np.argmax(deep_actions))
        regret.append(max(deep_actions) - deep_actions[fast_best])
        gap_changes.extend(abs((x - fast_actions[0]) - (y - deep_actions[0]))
                           for x, y in zip(fast_actions[1:], deep_actions[1:], strict=True))
    a, b = np.array(fast), np.array(deep)
    reports['budget_audit'] = dict(states=len(regret), outcomes=len(a),
                                  top_action_agreement=float(np.mean(rank_agreement)),
                                  mean_deep_regret_of_shallow_choice=float(np.mean(regret)),
                                  mean_abs_action_gap_delta=float(np.mean(gap_changes)),
                                  mean_abs_budget_delta=float(np.abs(a.mean(1) - b.mean(1)).mean()),
                                  mean_abs_draw_delta_64=float(np.abs(a[:, 0] - a[:, 1]).mean()),
                                  mean_abs_draw_delta_256=float(np.abs(b[:, 0] - b[:, 1]).mean()))
    reports['network_requests'] = sum(row['network_requests'] for row in rows)
    print(json.dumps(reports, indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    sampler = modes.add_parser('sample')
    sampler.add_argument('shard', type=Path)
    sampler.add_argument('out', type=Path)
    sampler.add_argument('--per-boss', type=int, default=100)
    sampler.add_argument('--audit-per-boss', type=int, default=10)
    sampler.add_argument('--seed', type=int, default=20261130)
    report = modes.add_parser('summarize')
    report.add_argument('pilot', type=Path)
    args = parser.parse_args()
    if args.mode == 'sample':
        if args.per_boss < 5 or not 0 < args.audit_per_boss <= args.per_boss:
            parser.error('require at least five states per boss and at least one audited state')
        sample(args.shard, args.out, args.per_boss, args.audit_per_boss, args.seed)
    else:
        summarize(args.pilot)


if __name__ == '__main__':
    main()
