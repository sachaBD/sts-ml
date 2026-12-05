import tempfile
import unittest
from pathlib import Path

import onnx
from onnx import TensorProto, helper

from apps.turn_tree.server import combat_models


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


if __name__ == '__main__':
    unittest.main()
