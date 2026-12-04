import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import onnx
from onnx import TensorProto, helper

from agents.combat.nn.layout import LAYOUT
from environments.run import native


def write_model(directory, width, encoding, value, feature):
    directory.mkdir()
    model_input = helper.make_tensor_value_info('tokens', TensorProto.FLOAT, ['batch', 'tokens', width])
    outputs = [
        helper.make_tensor_value_info('value', TensorProto.FLOAT, ['batch']),
        helper.make_tensor_value_info('logits', TensorProto.FLOAT, ['batch', 'tokens']),
    ]
    nodes = [
        helper.make_node('Gather', ['tokens', 'feature'], ['logits'], axis=2),
        helper.make_node('Gather', ['logits', 'first'], ['first_logit'], axis=1),
        helper.make_node('Mul', ['first_logit', 'zero'], ['zeros']),
        helper.make_node('Add', ['zeros', 'critic'], ['value']),
    ]
    initializers = [
        helper.make_tensor('feature', TensorProto.INT64, [], [feature]),
        helper.make_tensor('first', TensorProto.INT64, [], [0]),
        helper.make_tensor('zero', TensorProto.FLOAT, [], [0.]),
        helper.make_tensor('critic', TensorProto.FLOAT, [], [value]),
    ]
    graph = helper.make_graph(nodes, encoding, [model_input], outputs, initializers)
    model = helper.make_model(graph, ir_version=9, opset_imports=[helper.make_opsetid('', 13)])
    onnx.save(model, directory / 'model.onnx')
    (directory / 'network.toml').write_text(
        f'encoding = "{encoding}"\ndeployments = []\n[cpu]\nfile = "model.onnx"\nlanes = 2\nbatch = 8\n',
    )


class NativeCollectorTest(unittest.TestCase):
    def test_batching_preserves_seeded_trajectories_and_replay(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            combat = root / 'combat'
            macro = root / 'macro'
            write_model(combat, LAYOUT.width, 'inventory_v1', .5, 0)
            write_model(macro, 65, 'overworld', 1.5, 7)
            jobs = ''.join(json.dumps({'seed': seed, 'policy_seed': seed + 100, 'search_seed': seed + 200}) + '\n'
                           for seed in (17, 27, 37, 47))
            args = [BINARY, '--cpu', '--combat', str(combat), '--macro', str(macro),
                    '--sample-macro', '--deck-tokens', '--record-strategy', '--telemetry', str(root / 'telemetry.jsonl')]

            def collect(actors, parallel, *, search=False):
                command = args
                if search:
                    command = [arg for arg in args if arg != '--sample-macro'] + [
                        '--search-budget', '2', '--outcome-success-weight', '0.5']
                result = subprocess.run(
                    [*command, '--actors', str(actors), '--parallel', str(parallel)],
                    input=jobs, text=True, capture_output=True, timeout=30,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                return sorted((json.loads(line) for line in result.stdout.splitlines()), key=lambda row: row['index'])

            serial = collect(1, 1)
            self.assertEqual(serial, collect(2, 4))
            self.assertEqual(len(serial), 4)
            for row in serial:
                self.assertGreater(row['fights'], 0)
                self.assertTrue(row['strategy'][0]['deck'])
                self.assertTrue(all(0 <= step['action'] < len(step['actions']) for step in row['strategy']))
                floors = [(end['floor'], end['hp']) for end in row['floor_ends']]
                end = row['floor'] + (not row['capped'])
                self.assertEqual([floor for floor, _ in floors], list(range(row['start_floor'], end)))
                if row['outcome'] == 'death':
                    self.assertEqual(floors[-1], (row['floor'], 0))
                replay = native().Run(row['seed'])
                replay.restore(row['prefix'])
                self.assertTrue(replay.ended)
                self.assertEqual((replay.act, replay.floor, replay.hp, replay.won, replay.capped),
                                 (row['act'], row['floor'], row['hp'], row['heart_win'], row['capped']))

            searched = collect(2, 4, search=True)
            self.assertEqual(len(searched), len(serial))
            self.assertGreater(sum(row['search_combat_inferences'] for row in searched), 0)
            for row in searched:
                for step in row['strategy']:
                    self.assertEqual(len(step['search_policy']), len(step['actions']))
                    self.assertAlmostEqual(sum(step['search_policy']), 1.)

    def _run_collector(self, root, extra_args, jobs, *, check=True):
        combat = root / 'combat'
        macro = root / 'macro'
        if not combat.exists():
            write_model(combat, LAYOUT.width, 'inventory_v1', .5, 0)
        if not macro.exists():
            write_model(macro, 65, 'overworld', 1.5, 7)
        command = [BINARY, '--cpu', '--combat', str(combat), '--macro', str(macro),
                   '--telemetry', str(root / 'telemetry.jsonl'), *extra_args]
        result = subprocess.run(command, input=jobs, text=True, capture_output=True, timeout=60)
        if check:
            self.assertEqual(result.returncode, 0, result.stderr)
            return sorted((json.loads(line) for line in result.stdout.splitlines()), key=lambda row: row['index'])
        return result

    def test_playout_cap_randomizes_fast_and_full_searches(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            seeds = (17, 27, 37, 47, 57, 67)
            jobs = ''.join(json.dumps({'seed': seed, 'search_seed': seed + 1000}) + '\n' for seed in seeds)
            base = ['--record-strategy', '--search-budget', '8', '--search-fast-budget', '2',
                    '--search-full-share', '0.25', '--search-noise', '1']

            serial = self._run_collector(root, [*base, '--actors', '1', '--parallel', '1'], jobs)
            batched = self._run_collector(root, [*base, '--actors', '2', '--parallel', '4'], jobs)
            self.assertEqual(serial, batched)

            total_searches = sum(row['searches'] for row in serial)
            total_full = sum(row['full_searches'] for row in serial)
            self.assertGreater(total_full, 0)
            self.assertLess(total_full, total_searches)

            for row in serial:
                self.assertGreater(row['searches'], 0)
                self.assertEqual(len(row['strategy']), row['full_searches'])
                self.assertLessEqual(row['full_searches'], row['searches'])
                for step in row['strategy']:
                    self.assertEqual(len(step['search_policy']), len(step['actions']))
                    self.assertTrue(math.isclose(sum(step['search_policy']), 1., rel_tol=1e-6, abs_tol=1e-6))
                    self.assertTrue(0 <= step['action'] < len(step['actions']))
                    self.assertTrue(math.isfinite(step['return']))
                replay = native().Run(row['seed'])
                replay.restore(row['prefix'])
                self.assertTrue(replay.ended)
                self.assertEqual((replay.act, replay.floor, replay.hp, replay.won, replay.capped),
                                 (row['act'], row['floor'], row['hp'], row['heart_win'], row['capped']))

            fast_only = self._run_collector(
                root, ['--actors', '2', '--parallel', '4', '--search-budget', '8',
                       '--search-fast-budget', '2', '--search-full-share', '0', '--search-noise', '1'], jobs,
            )
            full_only = self._run_collector(
                root, ['--actors', '2', '--parallel', '4', '--search-budget', '8',
                       '--search-fast-budget', '2', '--search-full-share', '1', '--search-noise', '1'], jobs,
            )
            search_inferences = lambda rows: sum(r['search_macro_inferences'] + r['search_combat_inferences']
                                                 for r in rows)
            self.assertLess(search_inferences(fast_only), search_inferences(serial))
            self.assertLess(search_inferences(serial), search_inferences(full_only))

    def test_fast_search_omits_root_gumbel_noise(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            jobs = ''.join(json.dumps({'seed': seed, 'search_seed': seed + 2000}) + '\n' for seed in (17, 27, 37, 47))
            fast_quiet = self._run_collector(
                root, ['--actors', '2', '--parallel', '4', '--record-strategy', '--search-budget', '8',
                       '--search-fast-budget', '2', '--search-full-share', '0', '--search-noise', '0'], jobs,
            )
            fast_noisy = self._run_collector(
                root, ['--actors', '2', '--parallel', '4', '--record-strategy', '--search-budget', '8',
                       '--search-fast-budget', '2', '--search-full-share', '0', '--search-noise', '10'], jobs,
            )
            self.assertEqual(fast_quiet, fast_noisy)
            for row in fast_quiet:
                self.assertGreater(row['searches'], 0)
                self.assertEqual(row['full_searches'], 0)
                self.assertEqual(row['strategy'], [])

            full_quiet = self._run_collector(
                root, ['--actors', '2', '--parallel', '4', '--record-strategy', '--search-budget', '8',
                       '--search-fast-budget', '2', '--search-full-share', '1', '--search-noise', '0'], jobs,
            )
            full_noisy = self._run_collector(
                root, ['--actors', '2', '--parallel', '4', '--record-strategy', '--search-budget', '8',
                       '--search-fast-budget', '2', '--search-full-share', '1', '--search-noise', '10'], jobs,
            )
            self.assertNotEqual([r['prefix'] for r in full_quiet], [r['prefix'] for r in full_noisy])

    def test_full_search_returns_discount_across_fast_steps(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            discount = 0.9
            jobs = ''.join(json.dumps({'seed': seed, 'search_seed': seed + 3000}) + '\n' for seed in (17, 27, 37, 47))
            baseline = self._run_collector(
                root, ['--actors', '2', '--parallel', '4', '--record-strategy', '--discount', str(discount)], jobs,
            )
            randomized = self._run_collector(
                root, ['--actors', '2', '--parallel', '4', '--record-strategy', '--discount', str(discount),
                       '--search-budget', '2', '--search-fast-budget', '0', '--search-full-share', '0.5',
                       '--search-noise', '0', '--search-value-scale', '1e-9'], jobs,
            )
            checked_gap = False
            for base_row, cap_row in zip(baseline, randomized):
                self.assertEqual(base_row['prefix'], cap_row['prefix'])
                self.assertEqual(cap_row['searches'], len(base_row['strategy']))
                self.assertEqual(len(cap_row['strategy']), cap_row['full_searches'])
                value = 0.
                expected = [0.] * len(base_row['strategy'])
                for index in range(len(base_row['strategy']) - 1, -1, -1):
                    value = base_row['strategy'][index]['reward'] + discount * value
                    expected[index] = value
                for step in cap_row['strategy']:
                    index = step['step']
                    self.assertEqual(step['action'], base_row['strategy'][index]['action'])
                    self.assertTrue(math.isclose(step['reward'], base_row['strategy'][index]['reward'],
                                                 rel_tol=1e-9, abs_tol=1e-12))
                    self.assertTrue(math.isclose(step['return'], expected[index], rel_tol=1e-9, abs_tol=1e-12))
                if 0 < cap_row['full_searches'] < cap_row['searches']:
                    checked_gap = True
            self.assertTrue(checked_gap)

    def test_playout_cap_rejects_invalid_flags(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            jobs = json.dumps({'seed': 17, 'search_seed': 1}) + '\n'
            for bad_args in (
                ['--search-budget', '8', '--search-fast-budget', '2'],
                ['--search-budget', '8', '--search-full-share', '0.25'],
                ['--search-fast-budget', '2', '--search-full-share', '0.25'],
                ['--search-budget', '4', '--search-fast-budget', '8', '--search-full-share', '0.25'],
            ):
                result = self._run_collector(root, bad_args, jobs, check=False)
                self.assertNotEqual(result.returncode, 0, bad_args)


if __name__ == '__main__':
    BINARY = sys.argv.pop(1)
    unittest.main()
