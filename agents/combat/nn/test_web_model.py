import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

from .web_model import web_manifest


class WebModelTest(unittest.TestCase):
    def test_resolves_external_files_relative_to_the_graph(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / 'network.toml').write_text('encoding="entity"\n[cpu]\nfile="cpu/graph.onnx"\n')
            (directory / 'cpu').mkdir()
            graph = helper.make_graph([], 'test', [], [], [numpy_helper.from_array(np.ones(4), 'weights')])
            onnx.save_model(helper.make_model(graph), directory / 'cpu/graph.onnx',
                            save_as_external_data=True, location='weights.bin', size_threshold=0)
            manifest = web_manifest(directory)
            self.assertEqual(manifest, dict(encoding='entity', onnx='cpu/graph.onnx', external=['weights.bin']))
            (directory / 'cpu/weights.bin').unlink()
            with self.assertRaises(FileNotFoundError):
                web_manifest(directory)


if __name__ == '__main__':
    unittest.main()
