"""Play one VOI operating point with inference batched across independent fights."""
import argparse
import json
from math import isfinite
from multiprocessing import get_context
from multiprocessing.connection import wait
from pathlib import Path
import subprocess
from time import perf_counter

from .benchmark import bridge_environment, fight_commands, observation_model
from .client import exchange


def controller(pipe, args, indexed_starts):
    config, weights, settings = observation_model(args.observation_model)
    starts = iter(indexed_starts)
    active = {}

    def add(commands):
        for index, row in starts:
            fight = fight_commands(row['start'], args.price, args.cap, model_config=config,
                                   thinking_weights=weights, shortlist=args.shortlist)
            commands.append(dict(id=index, start=next(fight)))
            active[index] = row, fight
            break

    commands = []
    for _ in range(args.slots):
        add(commands)
    results = []
    while commands:
        pipe.send((commands, results))
        replies = pipe.recv()
        commands, results = [], []
        for index, reply in replies:
            row, fight = active[index]
            try:
                commands.append(dict(id=index, command=fight.send(reply)))
            except StopIteration as done:
                results.append(dict(fight_id=row['fight_id'], encounter=row['start']['encounter'],
                                    cap=args.cap, shortlist=args.shortlist, adaptive_scale=False,
                                    observation_model=settings, arms=[done.value]))
                del active[index]
                add(commands)
    pipe.send(([], results))


def run(args, starts, out):
    ctx = get_context('spawn')
    processes = []
    live = set()
    began = perf_counter()
    try:
        for i in range(min(args.workers, len(starts))):
            parent, child = ctx.Pipe()
            worker = ctx.Process(target=controller, args=(child, args, list(enumerate(starts))[i::args.workers]))
            worker.start()
            child.close()
            processes.append((worker, parent))
            live.add(parent)
        command = [args.bridge, args.model]
        with subprocess.Popen(command, env=bridge_environment(True), stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, text=True) as bridge:
            try:
                completed = 0
                while live:
                    ready = wait(live)
                    # A short gather window lets independent workers share the same evaluation wave.
                    ready.extend(wait(live.difference(ready), timeout=.001) if len(ready) < len(live) else ())
                    wave, owners = [], []
                    for pipe in ready:
                        commands, results = pipe.recv()
                        for row in results:
                            print(json.dumps(row), file=out)
                        if results:
                            out.flush()
                            completed += len(results)
                        if commands:
                            owners.append((pipe, len(commands)))
                            wave.extend(commands)
                        else:
                            live.remove(pipe)
                    if wave:
                        replies = exchange(bridge, wave)
                        for pipe, count in owners:
                            pipe.send([(row['id'], reply) for row, reply in zip(wave[:count], replies[:count], strict=True)])
                            del wave[:count], replies[:count]
                        if replies:
                            raise RuntimeError('extra bridge replies')
            finally:
                bridge.stdin.close()
            if bridge.wait():
                raise RuntimeError('batched bridge failed')
        if completed != len(starts):
            raise RuntimeError('incomplete benchmark')
        seconds = perf_counter() - began
        print(json.dumps(dict(fights=completed, seconds=seconds, fights_per_second=completed / seconds)))
    finally:
        for worker, pipe in processes:
            if worker.is_alive():
                worker.terminate()
            worker.join()
            pipe.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('bridge', 'model', 'starts', 'out'):
        parser.add_argument('--' + name, required=True, type=Path)
    parser.add_argument('--observation-model', type=Path)
    parser.add_argument('--price', type=float, help='omit for greedy')
    parser.add_argument('--workers', type=int, default=8, help='Python search processes')
    parser.add_argument('--slots', type=int, default=16, help='active fights per process')
    parser.add_argument('--shortlist', type=int, default=5)
    parser.add_argument('--cap', type=int, default=128)
    args = parser.parse_args()
    if args.cap < 0 or min(args.workers, args.slots, args.shortlist) < 1:
        parser.error('invalid cap, shortlist or worker counts')
    if args.price is not None and (not isfinite(args.price) or args.price < 0):
        parser.error('price must be finite and nonnegative')
    with args.starts.open() as source:
        starts = [json.loads(line) for line in source]
    if not starts or len({r['fight_id'] for r in starts}) != len(starts):
        parser.error('expected distinct, nonempty fight starts')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x') as out:
        run(args, starts, out)


if __name__ == '__main__':
    main()
