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
from agents.overworld.policy import RunPolicy, imitation_loss


class MacroReadout(torch.nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.policy = policy

    def forward(self, tokens):
        return self.policy.readout(tokens)


def export_cpu(directory, model, readout, outputs, lanes):
    directory.mkdir()
    torch.onnx.export(readout.eval(), (model.example_tokens(),), str(directory / CPU_MODEL),
                      dynamo=True, input_names=['tokens'], output_names=outputs,
                      dynamic_shapes={'tokens': {0: torch.export.Dim('batch'), 1: torch.export.Dim('tokens')}})
    manifest = dict(encoding=model.encoding, deployments=[], cpu=dict(file=CPU_MODEL, lanes=lanes, batch=32))
    (directory / MANIFEST).write_text(tomli_w.dumps(manifest))


def monte_carlo(result):
    value = 0.
    for row in reversed(result['strategy']):
        value = row['reward'] + result['discount'] * value
        row['return'] = value
    return result['strategy']


def collect(args, directory, combat, macro, settings, seeds, rng):
    commands = [str(args.worker), '--cpu', '--combat', str(combat), '--macro', str(macro),
                '--parallel', str(args.parallel), '--record-strategy',
                '--progress-reward', str(settings['progress_reward']),
                '--search-budget', str(args.budget), '--search-noise', '1',
                '--telemetry', str(directory / 'telemetry.jsonl')]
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
    settings = source['settings']
    if not (settings.get('progress_credit') and settings.get('act_clear_credit')):
        raise ValueError('warm-start requires an act-clear checkpoint with a matching return convention')
    policy = RunPolicy(source['state_width'], deck_tokens=settings.get('deck_tokens', False)).to(device)
    policy.load_state_dict(source['strategic'])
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
        export_cpu(directory / 'teacher', macro, MacroReadout(macro), ['value', 'logits'], args.lanes)
        del macro
        start_seed = args.seed + round_index * args.episodes
        results = collect(args, directory, combat_export, directory / 'teacher', settings,
                          range(start_seed, start_seed + args.episodes), rng)
        rows = [row for result in results for row in monte_carlo(result)]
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
                      loss=sum(loss * n for loss, n in losses) / sum(n for _, n in losses))
        keys = ('macro_inferences', 'combat_inferences', 'search_macro_inferences', 'search_combat_inferences')
        report.update({key: sum(r[key] for r in results) for key in keys})
        print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--worker', type=Path, default=Path('build') / os.getenv('STSRL_BUILD_DIR', 'main')
                        / 'apps/run_rl/run_play')
    parser.add_argument('--device', default='cpu', help='training device; native inference uses CPU')
    parser.add_argument('--seed', required=True, type=int, help='first fresh run seed')
    for name, default in dict(episodes=32, rounds=1, parallel=16, lanes=4, epochs=2, budget=16, batch_size=128).items():
        parser.add_argument('--' + name.replace('_', '-'), type=int, default=default)
    parser.add_argument('--lr', type=float, default=1e-4)
    args = parser.parse_args()
    if min(args.episodes, args.rounds, args.parallel, args.lanes, args.epochs, args.budget, args.batch_size) < 1:
        parser.error('episode, round, parallel, lane, epoch, budget and batch counts must be positive')
    if not 0 <= args.seed <= (1 << 64) - args.episodes * args.rounds:
        parser.error('run seeds must fit in 64 bits')
    train(args)


if __name__ == '__main__':
    main()
