"""Play full fights, either one operating point per run or paired in one journal."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import json
from itertools import islice
from math import isfinite
from pathlib import Path
import subprocess
from time import perf_counter

from agents.combat.player.play import gpu_environment
from agents.combat.search.voi.tree_estimates import EstimateConfig
from agents.combat.search.voi.decision_table import PlayRow, build_decision_table, choose_row
from agents.combat.search.voi.estimation import ObservationModel
from agents.combat.search.voi.priors import DEFAULT_SHORTLIST
from agents.combat.search.voi.tree_observations import record_probe, start_tree
from agents.combat.search.voi.scorer import DEFAULT_SCORER, RowScorer
from agents.combat.search.voi.table import Belief, DecisionTable, adaptive_belief

from ..client import exchange


@dataclass(frozen=True)
class DecisionResult:
    move: int
    greedy_move: int
    probes: int
    probe_requests: int
    hit_probe_cap: bool


def probe_commands(tree, step, observe):
    parent_slot = int(tree.nodes[step.node_id].sim_ref)
    result = yield {'step': {'node': parent_slot, 'action': step.action_idx, 'world': step.world}}
    logits = result.get('logits', ())
    observe(step, value=result['value'], chance=result['chance'], turn=result['turn'],
            actions=[str(i) for i in range(len(logits))], logits=logits, thinking=result.get('thinking', ()),
            state_key=result.get('key'), sim_ref=result['slot'], terminal=result['terminal'])
    return result['requests']


def legacy_commands(table, price, budget):
    requests = 0
    for spent in range(budget):
        step = table.select(price, budget - spent)
        if step is None:
            return DecisionResult(table.best_move(), int(table.actions[0]), spent, requests, False)
        requests += yield from probe_commands(table.tree, step, table.observe_step)
    return DecisionResult(table.best_move(), int(table.actions[0]), budget, requests, budget > 0)


def decision_commands(tree, price, budget, config, thinking_weights, *, shortlist=DEFAULT_SHORTLIST):
    requests = 0
    greedy_move = tree.nodes[0].edges[0].action_idx
    for spent in range(budget + 1):
        rows = build_decision_table(tree, price, budget - spent, config=config, thinking_weights=thinking_weights)
        choice = choose_row(rows)
        if isinstance(choice, PlayRow):
            return DecisionResult(choice.move, greedy_move, spent, requests, 0 < budget == spent)
        requests += yield from probe_commands(tree, choice.step,
                              lambda step, **result: record_probe(tree, step, shortlist=shortlist, **result))
    raise AssertionError('the decision table must choose play when the probe budget is exhausted')


def drive(proc, commands):
    try:
        command = next(commands)
        while True:
            command = commands.send(exchange(proc, command))
    except StopIteration as done:
        return done.value


def decide(proc, tree, price, budget, config, thinking_weights, *, shortlist=DEFAULT_SHORTLIST):
    return drive(proc, decision_commands(tree, price, budget, config, thinking_weights, shortlist=shortlist))


def summarize_decisions(decisions):
    return dict(decisions=len(decisions),
                switches=sum(d.move != d.greedy_move for d in decisions),
                probes=sum(d.probes for d in decisions),
                probe_requests=sum(d.probe_requests for d in decisions),
                probe_caps=sum(d.hit_probe_cap for d in decisions))


def fight_commands(start, price, cap, belief_factory=Belief, scorer=DEFAULT_SCORER, *,
         selector="correlated", model_config=EstimateConfig(), thinking_weights=(), shortlist=DEFAULT_SHORTLIST):
    began = perf_counter()
    state = yield start
    greedy = price is None
    budget = 0 if greedy else cap
    decisions = []
    decisions_per_turn = Counter()
    probes_per_turn = Counter()
    while 'win' not in state:
        turn = state.get('turn', 0)
        decisions_per_turn[turn] += 1
        if selector == 'legacy':
            table = DecisionTable(state, sim_ref=0, belief_factory=belief_factory, scorer=scorer, shortlist=shortlist)
            decision = yield from legacy_commands(table, price, budget)
        else:
            tree = start_tree(state, sim_ref=0, shortlist=shortlist)
            decision = yield from decision_commands(tree, 0. if greedy else price, budget, model_config, thinking_weights,
                              shortlist=shortlist)
        decisions.append(decision)
        probes_per_turn[turn] += decision.probes
        state = yield {'play': decision.move}
    if 'turn' in state:
        turns = range(state['turn'] + 1)
        state['decisions_per_turn'] = [decisions_per_turn[turn] for turn in turns]
        state['probes_per_turn'] = [probes_per_turn[turn] for turn in turns]
    return dict(policy='greedy_network' if greedy else 'voi', price=price,
                elapsed_seconds=perf_counter() - began,
                **({} if greedy else dict(selector=selector)),
                **summarize_decisions(decisions), **state)


def play(proc, *args, **kwargs):
    return drive(proc, fight_commands(*args, **kwargs))


def bridge_environment(gpu):
    env = gpu_environment() if gpu else None
    if gpu and Path('/usr/lib/wsl/lib').is_dir():
        env['LD_LIBRARY_PATH'] += ':/usr/lib/wsl/lib'
    return env


def observation_model(path):
    settings = json.loads(path.read_text()) if path else {}
    weights = tuple(settings.pop('thinking_weights', ()))
    prior_scale = settings.pop('prior_scale', EstimateConfig().prior_scale)
    config = EstimateConfig(prior_scale=prior_scale, observation_model=ObservationModel(**settings))
    return config, weights, dict(**asdict(config.observation_model), prior_scale=prior_scale, thinking_weights=weights)


def iter_shard(args, starts):
    env = bridge_environment(args.gpu)
    belief_factory = adaptive_belief if args.adaptive_scale else Belief
    scorer = RowScorer.load(args.scorer) if args.scorer else DEFAULT_SCORER
    model_config, weights, observation_settings = observation_model(args.observation_model)
    legacy_only = args.legacy_selector or args.scorer or args.adaptive_scale
    selectors = ('legacy',) if legacy_only else ('correlated', 'legacy') if args.compare_legacy else ('correlated',)
    command = [args.bridge, args.model] + (['--gpu'] if args.gpu else [])
    with subprocess.Popen(command, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        try:
            for row in starts:
                arms = []
                if args.price is None:
                    arms.append(play(proc, row['start'], None, args.cap))
                arms.extend(play(proc, row['start'], price, args.cap, belief_factory, scorer,
                                 selector=selector, model_config=model_config, thinking_weights=weights,
                                 shortlist=args.shortlist)
                            for price in args.prices for selector in selectors)
                yield dict(fight_id=row['fight_id'], encounter=row['start']['encounter'],
                           cap=args.cap, shortlist=args.shortlist, adaptive_scale=args.adaptive_scale,
                           observation_model=observation_settings, arms=arms)
        finally:
            proc.stdin.close()
        if proc.wait():
            raise RuntimeError('bridge failed')


def shard(task):
    return list(iter_shard(*task))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ['bridge', 'model', 'starts', 'out']:
        parser.add_argument('--'+flag, required=True, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--price', type=float, help='run only VOI at this probe price')
    mode.add_argument('--greedy', action='store_true', help='run only the greedy network policy')
    mode.add_argument('--prices', nargs='+', type=float, help='paired mode: greedy plus these VOI prices')
    parser.add_argument('--cap', type=int, default=128, help='max expansion steps per decision')
    parser.add_argument('--shortlist', type=int, default=5, help='max policy actions retained per node')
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
    if args.compare_legacy and (args.greedy or args.price is not None):
        parser.error('--compare-legacy requires paired mode')
    if args.greedy:
        args.prices = []
    elif args.price is not None:
        args.prices = [args.price]
    elif args.prices is None:
        args.prices = [.002, .0005]
    if args.gpu and args.jobs != 1:
        parser.error('use one GPU bridge; independent workers would duplicate the engines')
    if args.cap < 0 or min(args.shortlist, args.jobs) < 1 or (args.limit is not None and args.limit < 1):
        parser.error('invalid cap, shortlist, jobs or limit')
    if any(not isfinite(p) or p < 0 for p in args.prices) or len(set(args.prices)) != len(args.prices):
        parser.error('prices must be finite, nonnegative and distinct')
    with args.starts.open() as f:
        rows = [json.loads(x) for x in islice(f, args.limit)]
    if not rows or len({r['fight_id'] for r in rows}) != len(rows):
        parser.error('expected distinct, nonempty fight starts')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x') as out:
        if args.jobs == 1:
            for result in iter_shard(args, rows):
                print(json.dumps(result), file=out, flush=True)
        else:
            with ProcessPoolExecutor(args.jobs) as pool:
                chunk = 8
                for batch in pool.map(shard, ((args, rows[i:i+chunk]) for i in range(0, len(rows), chunk))):
                    for result in batch:
                        print(json.dumps(result), file=out)
                    out.flush()


if __name__ == '__main__':
    main()
