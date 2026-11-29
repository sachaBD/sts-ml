"""Play paired full fights. Only the simulator bridge knows the game state or network."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from itertools import islice
from math import isfinite
from pathlib import Path
import subprocess
from time import perf_counter

from agents.combat.player.play import gpu_environment
from agents.combat.search.voi.backup import BackupConfig, estimate_tree
from agents.combat.search.voi.scorer import DEFAULT_SCORER, RowScorer
from agents.combat.search.voi.table import Belief, DecisionTable, adaptive_belief

from .client import exchange


def play(proc, start, price, cap, belief_factory=Belief, scorer=DEFAULT_SCORER, *,
         backup_config=None, use_backup=False):
    began = perf_counter()
    state = exchange(proc, start)
    decisions = switches = probes = probe_requests = probe_caps = 0
    disagreements = nested_rolls = 0
    root_value_delta_sum = 0.
    while 'win' not in state:
        table = DecisionTable(state, sim_ref=0, belief_factory=belief_factory, scorer=scorer)
        budget = cap if price is not None else 0
        spent = 0
        while (chosen := table.select(price, budget - spent)) is not None:
            parent_slot = int(table.tree.nodes[chosen.node_id].sim_ref)
            result = exchange(proc, {'step': {'node': parent_slot, 'action': chosen.action_idx, 'world': chosen.world}})
            logits = result.get('logits', ())
            table.observe_step(
                chosen,
                value=result['value'],
                chance=result['chance'],
                turn=result['turn'],
                actions=[str(i) for i in range(len(logits))],
                logits=logits,
                thinking=result.get('thinking', ()),
                state_key=result.get('key'),
                sim_ref=result['slot'],
                terminal=result['terminal'],
            )
            probes += 1
            probe_requests += result['requests']
            spent += 1
        move = table.best_move()
        if backup_config is not None and price is not None:
            estimate = estimate_tree(table.tree, backup_config)
            index = max(range(len(table.actions)), key=estimate.root_values.__getitem__)
            alternative = int(table.actions[index])
            disagreements += alternative != move
            root_value_delta_sum += estimate.nodes[0].value - max(table.root_values())
            nested_rolls += sum(e.sampled_in_bound_world for n in table.tree.nodes for e in n.edges)
            if use_backup:
                move = alternative
        probe_caps += budget > 0 and spent == budget
        switches += int(move != table.actions[0])
        decisions += 1
        state = exchange(proc, {'play': move})
    return dict(policy='greedy_network' if price is None else 'voi', price=price,
                decisions=decisions, switches=switches, probes=probes, probe_requests=probe_requests,
                probe_caps=probe_caps, elapsed_seconds=perf_counter() - began,
                **(dict(backup='stateless' if use_backup else 'belief', disagreements=disagreements,
                        nested_rolls=nested_rolls, root_value_delta_sum=root_value_delta_sum)
                   if backup_config is not None and price is not None else {}), **state)


def shard(task):
    args, starts = task
    results = []
    env = gpu_environment() if args.gpu else None
    if args.gpu and Path('/usr/lib/wsl/lib').is_dir():
        env['LD_LIBRARY_PATH'] += ':/usr/lib/wsl/lib'
    belief_factory = adaptive_belief if args.adaptive_scale else Belief
    scorer = RowScorer.load(args.scorer) if args.scorer else DEFAULT_SCORER
    config = (None if args.backup_chance_prior_count is None else
              BackupConfig(chance_prior_count=args.backup_chance_prior_count))
    command = [args.bridge, args.model] + (['--gpu'] if args.gpu else [])
    with subprocess.Popen(command, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        try:
            for row in starts:
                arms = [play(proc, row['start'], None, args.cap, belief_factory, scorer)]
                for price in args.prices:
                    for use_backup in (False,) if config is None else (False, True):
                        arms.append(play(proc, row['start'], price, args.cap, belief_factory, scorer,
                                         backup_config=config, use_backup=use_backup))
                results.append(dict(fight_id=row['fight_id'], encounter=row['start']['encounter'],
                                    adaptive_scale=args.adaptive_scale,
                                backup_chance_prior_count=args.backup_chance_prior_count, arms=arms))
        finally:
            proc.stdin.close()
        if proc.wait():
            raise RuntimeError('bridge failed')
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ['bridge', 'model', 'starts', 'out']:
        parser.add_argument('--'+flag, required=True, type=Path)
    parser.add_argument('--prices', nargs='+', type=float, default=[.002, .0005])
    parser.add_argument('--cap', type=int, default=12, help='max expansion steps per decision')
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--jobs', type=int, default=1)
    parser.add_argument('--scorer', type=Path)
    parser.add_argument('--adaptive-scale', action='store_true')
    parser.add_argument('--backup-chance-prior-count', type=float,
                        help='add a stateless final-move arm at each price, using this prior count')
    parser.add_argument('--gpu', action='store_true', help='TensorRT with CPU overflow; use the full checkpoint')
    args = parser.parse_args()
    if args.backup_chance_prior_count is not None:
        try:
            BackupConfig(chance_prior_count=args.backup_chance_prior_count)
        except ValueError as error:
            parser.error(str(error))
    if args.gpu and args.jobs != 1:
        parser.error('use one GPU bridge; independent workers would duplicate the engines')
    if args.cap < 0 or args.jobs < 1 or (args.limit is not None and args.limit < 1):
        parser.error('invalid budget, jobs or limit')
    if any(not isfinite(p) or p < 0 for p in args.prices) or len(set(args.prices)) != len(args.prices):
        parser.error('prices must be finite, nonnegative and distinct')
    with args.starts.open() as f:
        rows = [json.loads(x) for x in islice(f, args.limit)]
    if not rows or len({r['fight_id'] for r in rows}) != len(rows):
        parser.error('expected distinct, nonempty fight starts')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x') as out, ProcessPoolExecutor(args.jobs) as pool:
        chunk = len(rows) if args.gpu else 8
        for batch in pool.map(shard, ((args, rows[i:i+chunk]) for i in range(0, len(rows), chunk))):
            for result in batch:
                print(json.dumps(result), file=out)
            out.flush()


if __name__ == '__main__':
    main()
