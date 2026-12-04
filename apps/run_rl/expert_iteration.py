"""Warm-start macro expert iteration with a frozen greedy combat checkpoint."""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import random
import subprocess
from time import monotonic

import tomli_w
import torch

from agents.combat.nn.model import ModelSpec, build_model
from agents.combat.nn.pytorch_to_onnx import CPU_MODEL, MANIFEST, DeploymentReadout
from agents.overworld.outcome import OutcomeHeads
from agents.overworld.policy import RunPolicy, imitation_loss
from .targets import Objective, value_targets


class MacroReadout(torch.nn.Module):
    def __init__(self, policy, success_weight=None):
        super().__init__()
        self.policy = policy
        self.success_weight = success_weight

    def forward(self, tokens):
        return self.policy.readout(tokens, self.success_weight)


def export_cpu(directory, model, readout, outputs, lanes):
    directory.mkdir()
    torch.onnx.export(readout.eval(), (model.example_tokens(),), str(directory / CPU_MODEL),
                      dynamo=True, input_names=['tokens'], output_names=outputs,
                      dynamic_shapes={'tokens': {0: torch.export.Dim('batch'), 1: torch.export.Dim('tokens')}})
    manifest = dict(encoding=model.encoding, deployments=[], cpu=dict(file=CPU_MODEL, lanes=lanes, batch=32))
    (directory / MANIFEST).write_text(tomli_w.dumps(manifest))


def training_rows(result, objective=None):
    rows = result['strategy']
    if objective is not None:
        for row in rows:
            row['value_targets'] = value_targets(result, row['floor'], objective)
    return rows


def collect(args, directory, combat, macro, settings, seeds, rng, success_weight):
    commands = [str(args.worker), '--cpu', '--combat', str(combat), '--macro', str(macro),
                '--parallel', str(args.parallel), '--record-strategy',
                '--progress-reward', str(settings['progress_reward']),
                '--search-budget', str(args.budget), '--search-fast-budget', str(args.fast_budget),
                '--search-full-share', str(args.full_share), '--search-noise', '1',
                '--telemetry', str(directory / 'telemetry.jsonl')]
    if success_weight is not None:
        commands.extend(('--outcome-success-weight', str(success_weight)))
    for name in ('deck_tokens', 'route_prior', 'act3_goal', 'flat_act_clear_reward'):
        if settings.get(name):
            commands.append('--' + name.replace('_', '-'))
    jobs = ''.join(json.dumps(dict(seed=seed, search_seed=rng.getrandbits(64))) + '\n' for seed in seeds)
    data = directory / 'trajectories.jsonl'
    with data.open('w') as out, (directory / 'worker.log').open('w') as log:
        subprocess.run(commands, input=jobs, text=True, stdout=out, stderr=log, check=True)
    with data.open() as lines:
        return sorted(map(json.loads, lines), key=lambda result: result['index'])


def train(args):
    device = torch.device(args.device)
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    source = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    settings = dict(source['settings'])
    if not (settings.get('progress_credit') and settings.get('act_clear_credit')):
        raise ValueError('warm-start requires an act-clear checkpoint with a matching return convention')
    objective = Objective.ACT3 if settings.get('act3_goal') else Objective.HEART
    had_outcome = settings.get('outcome_heads', False)
    had_soft = settings.get('soft_policy', False)
    policy = RunPolicy(source['state_width'], deck_tokens=settings.get('deck_tokens', False),
                       outcome_last_floor=objective.last_floor if had_outcome else None, soft_policy=had_soft)
    policy.load_state_dict(source['strategic'])
    if args.outcome_heads and not had_outcome:
        policy.outcome_heads = OutcomeHeads(policy.actor.in_features, objective.last_floor)
    if args.soft_policy and not had_soft:
        policy.soft_actor = torch.nn.Linear(policy.actor.in_features, 1)
    settings.update(outcome_heads=policy.outcome_heads is not None, soft_policy=policy.soft_actor is not None)
    if args.success_weight and not settings['outcome_heads']:
        raise ValueError('--success-weight requires outcome heads')
    policy.to(device)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.lr)
    spec_fields = dict(source['combat']['spec'])
    version = spec_fields.pop('encoding_version', None)
    spec = ModelSpec(**spec_fields)
    if version is not None and version != spec.encoding_version:
        raise ValueError('incompatible combat checkpoint encoding')
    combat = build_model(spec)
    combat.load_state_dict(source['combat']['net'])

    args.out.mkdir(parents=True)
    combat_export = args.out / 'combat'
    combat_readout = DeploymentReadout(combat, False)
    export_cpu(combat_export, combat, combat_readout, combat_readout.output_names(), args.lanes)
    for round_index in range(args.rounds):
        began = monotonic()
        directory = args.out / f'round-{round_index + 1:04d}'
        directory.mkdir()
        macro = deepcopy(policy).cpu().eval()
        use_outcome = settings['outcome_heads'] and (had_outcome or round_index > 0)
        success_weight = args.success_weight if use_outcome else None
        export_cpu(directory / 'teacher', macro, MacroReadout(macro, success_weight), ['value', 'logits'], args.lanes)
        del macro
        start_seed = args.seed + round_index * args.episodes
        results = collect(args, directory, combat_export, directory / 'teacher', settings,
                          range(start_seed, start_seed + args.episodes), rng, success_weight)
        rows = [row for result in results
                for row in training_rows(result, objective if settings['outcome_heads'] else None)]
        losses = []
        for _ in range(args.epochs):
            rng.shuffle(rows)
            for start in range(0, len(rows), args.batch_size):
                chunk = rows[start:start + args.batch_size]
                optimizer.zero_grad(set_to_none=True)
                loss = imitation_loss(policy, chunk, device)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                losses.append((loss.item(), len(chunk)))
        if not losses:
            raise RuntimeError('no macro training rows')
        torch.save(dict(settings=settings, state_width=source['state_width'], strategic=policy.state_dict(),
                        combat={'spec': source['combat']['spec'], 'net': combat.state_dict()}), directory / 'trained.pt')
        report = dict(round=round_index + 1, runs=len(results), rows=len(rows), seconds=monotonic() - began,
                      loss=sum(loss * n for loss, n in losses) / sum(n for _, n in losses),
                      outcome_search=use_outcome, success_weight=success_weight)
        keys = ('searches', 'full_searches', 'macro_inferences', 'combat_inferences',
                'search_macro_inferences', 'search_combat_inferences')
        report.update({key: sum(r[key] for r in results) for key in keys})
        print(json.dumps(report), flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--worker', type=Path, default=Path('build') / os.getenv('STSRL_BUILD_DIR', 'main')
                        / 'apps/run_rl/run_play')
    parser.add_argument('--device', default='cpu', help='training device; native inference uses CPU')
    parser.add_argument('--seed', required=True, type=int, help='first fresh run seed')
    for name, default in dict(episodes=32, rounds=1, parallel=16, lanes=4, epochs=2, budget=16, batch_size=128).items():
        parser.add_argument('--' + name.replace('_', '-'), type=int, default=default)
    parser.add_argument('--fast-budget', type=int, default=None, help='fast search budget; defaults to budget // 4')
    parser.add_argument('--full-share', type=float, default=.25, help='full search probability per macro move')
    parser.add_argument('--outcome-heads', action='store_true')
    parser.add_argument('--soft-policy', action='store_true')
    parser.add_argument('--success-weight', type=float, default=0.)
    parser.add_argument('--lr', type=float, default=1e-4)
    args = parser.parse_args(argv)
    if min(args.episodes, args.rounds, args.parallel, args.lanes, args.epochs, args.budget, args.batch_size) < 1:
        parser.error('episode, round, parallel, lane, epoch, budget and batch counts must be positive')
    if args.fast_budget is None:
        args.fast_budget = max(1, args.budget // 4)
    if not 0 <= args.fast_budget <= args.budget:
        parser.error('--fast-budget must be between 0 and --budget')
    if not 0 < args.full_share <= 1:
        parser.error('--full-share must be in (0, 1]')
    if not 0 <= args.seed <= (1 << 64) - args.episodes * args.rounds:
        parser.error('run seeds must fit in 64 bits')
    if not 0 <= args.success_weight <= 1:
        parser.error('--success-weight must be in [0, 1]')
    return args


def main(argv=None):
    train(parse_args(argv))


if __name__ == '__main__':
    main()
