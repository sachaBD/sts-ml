import json
import math
import tempfile
import unittest
from pathlib import Path

import onnx
from onnx import TensorProto, helper

from apps.turn_tree.server import combat_models, fights, run_inference


def save_model(directory, encoding, cast_to):
    """A one-node graph casting its input to cast_to, exported as a network with a CPU file."""
    directory.mkdir(parents=True)
    node = helper.make_node('Cast', ['tokens'], ['value'], to=cast_to)
    graph = helper.make_graph([node], 'g', [helper.make_tensor_value_info('tokens', TensorProto.FLOAT, [1])],
                              [helper.make_tensor_value_info('value', cast_to, [1])])
    onnx.save(helper.make_model(graph), directory / 'model.onnx')
    (directory / 'network.toml').write_text(f'encoding = "{encoding}"\n[cpu]\nfile = "model.onnx"\n')


class CombatModelsTest(unittest.TestCase):
    def test_lists_float32_combat_networks_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs = Path(tmp)
            save_model(runs / 'a/combat', 'inventory_v1', TensorProto.FLOAT)
            save_model(runs / 'b/combat', 'entity', TensorProto.FLOAT16)
            save_model(runs / 'c/teacher', 'overworld', TensorProto.FLOAT)

            self.assertEqual([m['path'] for m in combat_models(runs)], ['a/combat'])

    def test_fights_reads_flat_combat_state_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'fights.jsonl'
            seed = (1 << 60) + 7
            rows = [
                {'fight_id': 'pre', 'state': {'encounter': 2, 'seed': seed, 'turn': None}},
                {'fight_id': 'live', 'state': {'encounter': 2, 'seed': seed, 'turn': 1}},
            ]
            path.write_text(''.join(json.dumps(r) + '\n' for r in rows))

            loaded = fights(path)
            self.assertEqual([(r['fight_id'], r['live']) for r in loaded], [('pre', False), ('live', True)])
            self.assertIn(str(seed), loaded[0]['state_json'])

    def test_backup_returns_log_odds_grid_and_sampled_world_spread(self):
        request = {
            'nodes': [
                {'value': 0.5, 'actions': [[1, 2]], 'logits': [0.0]},
                {'value': 0.25, 'actions': [], 'logits': []},
                {'value': 0.75, 'actions': [], 'logits': []},
            ],
            'settings': {
                'shared_sd': 0.1, 'node_sd': 0.1, 'logit_gap_scale': 0.1, 'gap_sd': 0.2,
                'chance_correlation': 1.0, 'deterministic_correlation': 1.0, 'bins': 32,
            },
        }
        result = run_inference(request)
        self.assertEqual(len(result['log_odds']), 32)
        self.assertEqual(len(result['estimates'][0]['mass']), 32)
        self.assertTrue(math.isfinite(result['actions'][0][0]['world_sd']))


if __name__ == '__main__':
    unittest.main()
