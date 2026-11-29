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
from agents.combat.search.voi.backup import BackupConfig, ObservationModel, estimate_tree
from agents.combat.search.voi.probe_forecast import CorrelatedForecast
from agents.combat.search.voi.stateless import StatelessDecision
from agents.combat.search.voi.scorer import DEFAULT_SCORER, RowScorer
from agents.combat.search.voi.table import Belief, DecisionTable, adaptive_belief

from .client import exchange


@dataclass(frozen=True)
class BackupComparison:
    belief_move: int
    stateless_move: int
    root_value_delta: float
    nested_rolls: int

    @property
    def disagrees(self) -> bool:
        return self.belief_move != self.stateless_move


@dataclass(frozen=True)
class DecisionResult:
    move: int
    greedy_move: int
    probes: int
    probe_requests: int
    hit_probe_cap: bool
    comparison: BackupComparison | None


def compare_backups(table: DecisionTable, config: BackupConfig) -> BackupComparison:
    """Compare the two final-move policies without changing the probe snapshot."""
    belief_values = table.root_values()
    stateless_values = estimate_tree(table.tree, config).root_values
    stateless_index = max(range(len(stateless_values)), key=stateless_values.__getitem__)
    return BackupComparison(
        belief_move=int(table.actions[belief_values.argmax()]),
        stateless_move=int(table.actions[stateless_index]),
        root_value_delta=max(stateless_values) - float(belief_values.max()),
        nested_rolls=sum(edge.sampled_in_bound_world for node in table.tree.nodes for edge in node.edges),
    )


def probe_frontier(proc, table, price, budget, *, continue_fraction=1.):
    """Run the existing selector, returning probe count and actual NN requests."""
    requests = 0
    for spent in range(budget):
        chosen = table.select(price * continue_fraction if spent else price, budget - spent)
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


def decide(proc, table, price, budget, backup_config, use_backup, *, continue_fraction=1.) -> DecisionResult:
    probes, requests = probe_frontier(proc, table, price, budget, continue_fraction=continue_fraction)
    comparison = None if backup_config is None else compare_backups(table, backup_config)
    if comparison is None:
        move = table.best_move()
    else:
        move = comparison.stateless_move if use_backup else comparison.belief_move
    return DecisionResult(move, int(table.actions[0]), probes, requests, 0 < budget == probes, comparison)


def summarize_decisions(decisions, *, compare, use_backup):
    """Reduce decision results to the journal's fight-level counters."""
    metrics = dict(decisions=len(decisions),
                   switches=sum(d.move != d.greedy_move for d in decisions),
                   probes=sum(d.probes for d in decisions),
                   probe_requests=sum(d.probe_requests for d in decisions),
                   probe_caps=sum(d.hit_probe_cap for d in decisions))
    if compare:
        comparisons = [d.comparison for d in decisions if d.comparison is not None]
        metrics.update(backup='stateless' if use_backup else 'belief',
                       disagreements=sum(c.disagrees for c in comparisons),
                       nested_rolls=sum(c.nested_rolls for c in comparisons),
                       root_value_delta_sum=sum((c.root_value_delta for c in comparisons), 0.))
    return metrics


def play(proc, start, price, cap, belief_factory=Belief, scorer=DEFAULT_SCORER, *,
         backup_config=None, use_backup=False, selector="one_eval", model_config=None, forecast=None):
    began = perf_counter()
    state = exchange(proc, start)
    greedy = price is None
    budget = 0 if greedy else cap
    config = None if greedy else backup_config
    if config is not None:
        selector = 'legacy'
    decisions = []
    while 'win' not in state:
        if selector == 'legacy':
            table = DecisionTable(state, sim_ref=0, belief_factory=belief_factory, scorer=scorer)
        else:
            table = StatelessDecision(state, sim_ref=0, config=model_config or BackupConfig(), forecast=forecast,
                                      chance_lookahead=selector == 'chance_lookahead')
        decision = decide(proc, table, price, budget, config, use_backup,
                          continue_fraction=.5 if selector == 'hysteresis' else 1.)
        decisions.append(decision)
        state = exchange(proc, {'play': decision.move})
    return dict(policy='greedy_network' if greedy else 'voi', price=price,
                elapsed_seconds=perf_counter() - began,
                **({} if greedy else dict(selector=selector)),
                **summarize_decisions(decisions, compare=config is not None, use_backup=use_backup), **state)


def operating_points(prices, include_stateless):
    """Run greedy once, then pair final-move policies at each requested price."""
    yield None, False
    for price in prices:
        yield price, False
        if include_stateless:
            yield price, True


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
    model_path = getattr(args, 'observation_model', None)
    observation_settings = None
    if model_path is not None:
        settings = json.loads(model_path.read_text())
        weights = tuple(settings.pop('thinking_weights', ()))
        prior_scale = settings.pop('prior_scale', BackupConfig().prior_scale)
        model_config = BackupConfig(prior_scale=prior_scale, observation_model=ObservationModel(**settings))
        forecast = CorrelatedForecast(weights)
        observation_settings = dict(**asdict(model_config.observation_model), prior_scale=prior_scale,
                                    thinking_weights=weights)
    command = [args.bridge, args.model] + (['--gpu'] if args.gpu else [])
    with subprocess.Popen(command, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        try:
            for row in starts:
                arms = [
                    play(proc, row['start'], price, args.cap, belief_factory, scorer,
                         backup_config=config, use_backup=use_backup,
                         selector='legacy' if args.scorer or args.adaptive_scale or getattr(args, "legacy_selector", False) else 'one_eval')
                    for price, use_backup in operating_points(args.prices, config is not None)
                ]
                if getattr(args, 'compare_legacy', False) and all(arm.get('selector') != 'legacy' for arm in arms):
                    arms.extend(play(proc, row['start'], price, args.cap, selector='legacy') for price in args.prices)
                if model_path is not None:
                    selectors = ('correlated', 'hysteresis', 'chance_lookahead') if getattr(args, 'compare_myopia', False) else ('correlated',)
                    arms.extend(play(proc, row['start'], price, args.cap, model_config=model_config,
                                     forecast=forecast, selector=selector)
                                for price in args.prices for selector in selectors)
                results.append(dict(fight_id=row['fight_id'], encounter=row['start']['encounter'],
                                    adaptive_scale=args.adaptive_scale,
                                backup_chance_prior_count=args.backup_chance_prior_count,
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
    parser.add_argument('--compare-myopia', action='store_true', help='pair chance lookahead and hysteresis against strict λ')
    parser.add_argument('--observation-model', type=Path,
                        help='JSON parameters for an additional paired correlated one-eval arm')
    parser.add_argument('--scorer', type=Path)
    parser.add_argument('--adaptive-scale', action='store_true')
    parser.add_argument('--backup-chance-prior-count', type=float,
                        help='add a stateless final-move arm at each price, using this prior count')
    parser.add_argument('--gpu', action='store_true', help='TensorRT with CPU overflow; use the full checkpoint')
    args = parser.parse_args()
    if args.compare_myopia and args.observation_model is None:
        parser.error('--compare-myopia requires --observation-model')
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
