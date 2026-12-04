import json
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
                self.assertEqual([floor for floor, _ in floors], sorted({floor for floor, _ in floors}))
                self.assertTrue(all(row['start_floor'] <= floor <= row['floor'] and hp >= 0
                                    for floor, hp in floors))
                if not row['capped']:
                    self.assertEqual(floors[-1][0], row['floor'])
                if row['outcome'] == 'death':
                    self.assertEqual(floors[-1], (row['floor'], 0))
                replay = native().Run(row['seed'])
                replay.restore(row['prefix'])
                self.assertTrue(replay.ended)
                self.assertEqual(replay.floor_ends, floors)
                self.assertEqual(replay.act3_clear_floor, row['act3_clear_floor'])
                self.assertEqual((replay.act, replay.floor, replay.hp, replay.won, replay.capped),
                                 (row['act'], row['floor'], row['hp'], row['heart_win'], row['capped']))

            searched = collect(2, 4, search=True)
            self.assertEqual(len(searched), len(serial))
            self.assertGreater(sum(row['search_combat_inferences'] for row in searched), 0)
            for row in searched:
                for step in row['strategy']:
                    self.assertEqual(len(step['search_policy']), len(step['actions']))
                    self.assertAlmostEqual(sum(step['search_policy']), 1.)


if __name__ == '__main__':
    BINARY = sys.argv.pop(1)
    unittest.main()
