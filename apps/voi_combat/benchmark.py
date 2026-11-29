"""Play paired full fights. Only the simulator bridge knows the game state or network."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import json
from itertools import islice
from math import isfinite
from pathlib import Path
import subprocess
from time import perf_counter

from agents.combat.player.play import gpu_environment
from agents.combat.search.voi.backup import BackupConfig
from agents.combat.search.voi.estimation import ObservationModel
from agents.combat.search.voi.stateless import StatelessDecision
from agents.combat.search.voi.scorer import DEFAULT_SCORER, RowScorer
from agents.combat.search.voi.table import Belief, DecisionTable, adaptive_belief

from .client import exchange


@dataclass(frozen=True)
class DecisionResult:
    move: int
    greedy_move: int
    probes: int
    probe_requests: int
    hit_probe_cap: bool


def probe_frontier(proc, table, price, budget):
    """Run the existing selector, returning probe count and actual NN requests."""
    requests = 0
    for spent in range(budget):
        chosen = table.select(price, budget - spent)
        if chosen is None:
            return spent, requests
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
        requests += result['requests']
    return budget, requests


def decide(proc, table, price, budget) -> DecisionResult:
    probes, requests = probe_frontier(proc, table, price, budget)
    return DecisionResult(table.best_move(), int(table.actions[0]), probes, requests, 0 < budget == probes)


def summarize_decisions(decisions):
    return dict(decisions=len(decisions),
                switches=sum(d.move != d.greedy_move for d in decisions),
                probes=sum(d.probes for d in decisions),
                probe_requests=sum(d.probe_requests for d in decisions),
                probe_caps=sum(d.hit_probe_cap for d in decisions))


def play(proc, start, price, cap, belief_factory=Belief, scorer=DEFAULT_SCORER, *,
         selector="correlated", model_config=BackupConfig(), thinking_weights=()):
    began = perf_counter()
    state = exchange(proc, start)
    greedy = price is None
    budget = 0 if greedy else cap
    decisions = []
    while 'win' not in state:
        if selector == 'legacy':
            table = DecisionTable(state, sim_ref=0, belief_factory=belief_factory, scorer=scorer)
        else:
            table = StatelessDecision(state, sim_ref=0, config=model_config, thinking_weights=thinking_weights)
        decision = decide(proc, table, price, budget)
        decisions.append(decision)
        state = exchange(proc, {'play': decision.move})
    return dict(policy='greedy_network' if greedy else 'voi', price=price,
                elapsed_seconds=perf_counter() - began,
                **({} if greedy else dict(selector=selector)),
                **summarize_decisions(decisions), **state)


def shard(task):
    args, starts = task
    results = []
    env = gpu_environment() if args.gpu else None
    if args.gpu and Path('/usr/lib/wsl/lib').is_dir():
        env['LD_LIBRARY_PATH'] += ':/usr/lib/wsl/lib'
    belief_factory = adaptive_belief if args.adaptive_scale else Belief
    scorer = RowScorer.load(args.scorer) if args.scorer else DEFAULT_SCORER
    settings = json.loads(args.observation_model.read_text()) if args.observation_model else {}
    weights = tuple(settings.pop('thinking_weights', ()))
    prior_scale = settings.pop('prior_scale', BackupConfig().prior_scale)
    model_config = BackupConfig(prior_scale=prior_scale, observation_model=ObservationModel(**settings))
    observation_settings = dict(**asdict(model_config.observation_model), prior_scale=prior_scale,
                                thinking_weights=weights)
    legacy_only = args.legacy_selector or args.scorer or args.adaptive_scale
    selectors = ('legacy',) if legacy_only else ('correlated', 'legacy') if args.compare_legacy else ('correlated',)
    command = [args.bridge, args.model] + (['--gpu'] if args.gpu else [])
    with subprocess.Popen(command, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        try:
            for row in starts:
                arms = [play(proc, row['start'], None, args.cap)]
                arms.extend(play(proc, row['start'], price, args.cap, belief_factory, scorer,
                                 selector=selector, model_config=model_config, thinking_weights=weights)
                            for price in args.prices for selector in selectors)
                results.append(dict(fight_id=row['fight_id'], encounter=row['start']['encounter'],
                                    adaptive_scale=args.adaptive_scale,
                                    observation_model=observation_settings, arms=arms))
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
    parser.add_argument('--legacy-selector', action='store_true', help='use the previous belief-based selector')
    parser.add_argument('--compare-legacy', action='store_true', help='add paired legacy selector arms')
    parser.add_argument('--observation-model', type=Path,
                        help='JSON parameter overrides for the correlated estimator and forecast')
    parser.add_argument('--scorer', type=Path)
    parser.add_argument('--adaptive-scale', action='store_true')
    parser.add_argument('--gpu', action='store_true', help='TensorRT with CPU overflow; use the full checkpoint')
    args = parser.parse_args()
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
