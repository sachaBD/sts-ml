import contextlib
from dataclasses import asdict
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from agents.combat.nn.model import ModelSpec, build_model
from agents.overworld.policy import RunPolicy
from apps.run_rl import expert_iteration


class ExpertIterationPlayoutCapTest(unittest.TestCase):
    def test_defaults_use_quarter_full_share_and_four_to_one_ratio(self):
        for budget in (4, 16, 32):
            args = expert_iteration.parse_args(
                ['--checkpoint', 'in.pt', '--out', 'out', '--seed', '1', '--budget', str(budget)],
            )
            self.assertEqual(args.full_share, 0.25)
            self.assertEqual(args.fast_budget, budget // 4)

        custom = expert_iteration.parse_args(
            ['--checkpoint', 'in.pt', '--out', 'out', '--seed', '1',
             '--budget', '16', '--fast-budget', '0', '--full-share', '1'],
        )
        self.assertEqual((custom.budget, custom.fast_budget, custom.full_share), (16, 0, 1.0))

    def test_rejects_invalid_playout_cap_arguments(self):
        base = ['--checkpoint', 'in.pt', '--out', 'out', '--seed', '1', '--budget', '8']
        for bad in (
            ['--fast-budget', '-1'],
            ['--fast-budget', '9'],
            ['--full-share', '0'],
            ['--full-share', '1.1'],
            ['--full-share', 'nan'],
        ):
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    expert_iteration.parse_args(base + bad)

    def test_train_passes_playout_cap_flags_and_keeps_combat_frozen(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            state_width = 16
            policy = RunPolicy(state_width, hidden=16, layers=1, heads=2, feed_forward=32)
            spec = ModelSpec(kind='inventory_v1', dim=16, layers=1, heads=2, value='win', auxiliary=False)
            combat = build_model(spec)
            checkpoint = root / 'start.pt'
            torch.save(dict(
                settings=dict(progress_credit=True, act_clear_credit=True, progress_reward=0.00025),
                state_width=state_width,
                strategic=policy.state_dict(),
                combat=dict(spec=asdict(spec), net=combat.state_dict()),
            ), checkpoint)

            captured = {}

            def fake_run(commands, *, input, text, stdout, stderr, check):
                captured['commands'] = commands
                jobs = [json.loads(line) for line in input.splitlines()]
                for index, job in enumerate(jobs):
                    row = dict(
                        step=2,
                        state=[0.0] * state_width,
                        actions=[[0.0] * 6, [1.0, 2.0, 0.0, 0.0, 0.0, 0.0]],
                        deck=[],
                        preferred=0,
                        action=1,
                        value=0.1,
                        floor=3,
                        cleared_act=0,
                        search_policy=[0.2, 0.8],
                        reward=0.01,
                        **{'return': 0.5},
                    )
                    stdout.write(json.dumps(dict(
                        index=index, seed=job['seed'], searches=4, full_searches=1,
                        macro_inferences=10, combat_inferences=20,
                        search_macro_inferences=6, search_combat_inferences=12,
                        discount=0.99, strategy=[row],
                    )) + '\n')

            args = expert_iteration.parse_args([
                '--checkpoint', str(checkpoint), '--out', str(root / 'run'), '--seed', '100',
                '--episodes', '2', '--rounds', '1', '--budget', '16', '--epochs', '1', '--batch-size', '2',
            ])
            buf = io.StringIO()
            with patch.object(expert_iteration, 'RunPolicy', lambda w, **kw: RunPolicy(
                    w, hidden=16, layers=1, heads=2, feed_forward=32, **kw)), \
                 patch.object(expert_iteration, 'export_cpu'), \
                 patch.object(expert_iteration.subprocess, 'run', side_effect=fake_run), \
                 contextlib.redirect_stdout(buf):
                expert_iteration.train(args)

            cmd = captured['commands']
            self.assertEqual(cmd[cmd.index('--search-budget') + 1], '16')
            self.assertEqual(cmd[cmd.index('--search-fast-budget') + 1], '4')
            self.assertEqual(cmd[cmd.index('--search-full-share') + 1], '0.25')
            self.assertEqual(cmd[cmd.index('--search-noise') + 1], '1')

            report = json.loads(buf.getvalue().strip())
            self.assertEqual(report['rows'], 2)
            self.assertEqual(report['searches'], 8)
            self.assertEqual(report['full_searches'], 2)

            trained = torch.load(root / 'run/round-0001/trained.pt', map_location='cpu', weights_only=True)
            for key, tensor in combat.state_dict().items():
                self.assertTrue(torch.equal(trained['combat']['net'][key], tensor))
            self.assertTrue(any(not torch.equal(trained['strategic'][k], v)
                                for k, v in policy.state_dict().items()))


if __name__ == '__main__':
    unittest.main()
