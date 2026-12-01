"""An exported model directory describes itself, and every model it names evaluates as the network does."""
from pathlib import Path
import tempfile
import tomllib
import unittest

import numpy as np
import onnxruntime
import torch

from agents.combat.nn.model import LOSS_BINS, WIN_BINS, ModelSpec, build_model
from agents.combat.nn.pytorch_to_onnx import MANIFEST, Cpu, Deployment, ModelExporter


class ExportedDirectory(unittest.TestCase):
    def test_the_manifest_names_models_that_match_the_network(self):
        torch.manual_seed(0)
        net = build_model(ModelSpec('entity', dim=8, layers=1, heads=1, value='outcome', auxiliary=True)).eval()
        deployments = (Deployment(6, (4, 2), lanes=2), Deployment(12, (2,), lanes=1))
        exporter = ModelExporter(net.spec, deployments, Cpu(lanes=1, batch=4), mixed_precision=False)
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            exporter.export(net, directory)
            with torch.no_grad():  # a second export reuses the traced graphs with new weights
                for parameter in net.parameters():
                    parameter.add_(0.1)
            exporter.export(net, directory)

            manifest = tomllib.loads((directory / MANIFEST).read_text())
            self.assertEqual(manifest['encoding'], net.encoding)
            self.assertEqual(len(manifest['deployments']), len(deployments))
            evaluated = [(manifest['cpu']['file'], net.example_tokens(3, 20))]  # longer than every deployment
            for described, deployment in zip(manifest['deployments'], deployments):
                self.assertEqual(len(described['files']), len(deployment.batches))
                evaluated += [(file, net.example_tokens(batch, deployment.tokens).half())
                              for file, batch in zip(described['files'], deployment.batches)]
            for file, tokens in evaluated:
                session = onnxruntime.InferenceSession(str(directory / file), providers=['CPUExecutionProvider'])
                with torch.no_grad():
                    expected = net(tokens.float())
                    context, _ = net.heads(tokens.float())
                    outcomes = context[:, :LOSS_BINS + WIN_BINS].softmax(-1)
                self.assertEqual([o.name for o in session.get_outputs()], ['value', 'logits', 'outcome'])
                predictions = session.run(None, {'tokens': tokens.numpy()})
                for actual, value in zip(predictions, (*expected, outcomes), strict=True):
                    np.testing.assert_allclose(actual, value.numpy(), rtol=1e-4, atol=1e-4)

    def test_win_only_models_keep_the_existing_outputs(self):
        net = build_model(ModelSpec('entity', dim=8, layers=1, heads=1, value='win', auxiliary=False))
        exporter = ModelExporter(net.spec, (Deployment(6, (2,), lanes=1),), Cpu(lanes=1, batch=2), mixed_precision=False)
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            exporter.export(net, directory)
            manifest = tomllib.loads((directory / MANIFEST).read_text())
            files = [manifest['cpu']['file'], *manifest['deployments'][0]['files']]
            for file in files:
                session = onnxruntime.InferenceSession(str(directory / file), providers=['CPUExecutionProvider'])
                self.assertEqual([o.name for o in session.get_outputs()], ['value', 'logits'])


if __name__ == '__main__':
    unittest.main()
