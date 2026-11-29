"""Collect paired root observations on the greedy path, independent of the VOI buy rule."""
import argparse
from itertools import islice
import json
from pathlib import Path
import subprocess

from .client import exchange


def paired_probes(proc, start, *, worlds, stride, decisions, actions):
    root = exchange(proc, start)
    decision = recorded = 0
    while 'win' not in root:
        order = sorted(range(len(root['logits'])), key=lambda a: -root['logits'][a])
        if recorded < decisions and decision % stride == 0:
            probes = []
            for action in order[:actions]:
                for world in range(worlds):
                    result = exchange(proc, {'step': dict(node=0, action=action, world=world)})
                    probes.append(dict(action=action, world=world, value=result['value'],
                                       chance=result['chance'], terminal=result['terminal']))
                    if not result['chance']:
                        break
            yield dict(observation=root['key'], decision=decision, value=root['value'],
                       logits=root['logits'], thinking=root.get('thinking', []), probes=probes)
            recorded += 1
        root = exchange(proc, {'play': order[0]})
        decision += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('bridge', 'model', 'starts', 'out'):
        parser.add_argument('--' + name, required=True, type=Path)
    parser.add_argument('--worlds', type=int, default=4)
    parser.add_argument('--stride', type=int, default=4)
    parser.add_argument('--decisions', type=int, default=12)
    parser.add_argument('--actions', type=int, default=4)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    if min(args.worlds, args.stride, args.decisions, args.actions) < 1 or args.limit is not None and args.limit < 1:
        parser.error('counts must be positive')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.starts.open() as starts, args.out.open('x') as out:
        with subprocess.Popen([args.bridge, args.model], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              text=True) as proc:
            try:
                for line in islice(starts, args.limit):
                    row = json.loads(line)
                    for snapshot in paired_probes(proc, row['start'], worlds=args.worlds, stride=args.stride,
                                                  decisions=args.decisions, actions=args.actions):
                        print(json.dumps(dict(fight_id=row['fight_id'], encounter=row['start']['encounter'],
                                              **snapshot), allow_nan=False), file=out, flush=True)
            finally:
                proc.stdin.close()
            if proc.wait():
                raise RuntimeError('bridge failed')


if __name__ == '__main__':
    main()
