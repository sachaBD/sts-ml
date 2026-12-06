import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from zipfile import ZipFile

import numpy as np

from .package_web import package_site
from .server import handle_request, run_inference


SAMPLE_REQUEST = {
    'nodes': [
        {'value': 0.65, 'actions': [[1], [2, 3]], 'logits': [1.0, 0.2]},
        {'value': 0.58, 'actions': [], 'logits': []},
        {'value': 0.72, 'actions': [], 'logits': []},
        {'value': None, 'actions': [], 'logits': None},
    ],
    'settings': {
        'shared_sd': 0.10,
        'node_sd': 0.10,
        'logit_gap_scale': 0.10,
        'gap_sd': 0.20,
        'bins': 32,
    },
}


class StaticWebPackageTest(unittest.TestCase):
    def test_packaged_python_zip_runs_without_scipy_and_matches_server(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'site'
            versioned = package_site(out)
            archive = out / versioned / 'python.zip'
            self.assertTrue(archive.is_file())
            self.assertIn(f'<script src="{versioned}/web.js"></script>', (out / 'index.html').read_text())

            unpacked = Path(tmp) / 'unpacked'
            with ZipFile(archive) as bundle:
                bundle.extractall(unpacked)
            probe = (
                'import json, os, sys\n'
                'repo = os.path.realpath(sys.argv[3])\n'
                'sys.path = [p for p in sys.path if os.path.realpath(p or ".") != repo]\n'
                'sys.modules["scipy"] = None\n'
                'sys.modules["scipy.integrate"] = None\n'
                'sys.path.insert(0, sys.argv[1])\n'
                'from apps.bayesian_tree_explorer.server import handle_request\n'
                'req = json.loads(sys.argv[2])\n'
                'bad = {"nodes": [{"value": 0.5, "actions": [[]], "logits": [0.0]}], "settings": req["settings"]}\n'
                'print(json.dumps({"ok": handle_request(req), "bad": handle_request(bad)}))\n'
            )
            repo_root = str(Path(__file__).resolve().parents[2])
            result = subprocess.run(
                [sys.executable, '-c', probe, str(unpacked), json.dumps(SAMPLE_REQUEST), repo_root],
                cwd=tmp,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            payload = json.loads(result.stdout)
            expected = run_inference(SAMPLE_REQUEST)
            self.assertEqual(payload['ok']['grid'], list(expected['grid']))
            for got, want in zip(payload['ok']['estimates'], expected['estimates']):
                self.assertAlmostEqual(got['mean'], want['mean'], places=12)
                self.assertAlmostEqual(got['sd'], want['sd'], places=12)
                np.testing.assert_allclose(got['mass'], want['mass'], atol=1e-12, rtol=0)
            for got_row, want_row in zip(payload['ok']['actions'], expected['actions']):
                for got, want in zip(got_row, want_row):
                    self.assertAlmostEqual(got['mean'], want['mean'], places=12)
                    self.assertAlmostEqual(got['sd'], want['sd'], places=12)
                    np.testing.assert_allclose(got['mass'], want['mass'], atol=1e-12, rtol=0)
            self.assertEqual(payload['bad'], handle_request({
                'nodes': [{'value': 0.5, 'actions': [[]], 'logits': [0.0]}],
                'settings': SAMPLE_REQUEST['settings'],
            }))

    def test_packaging_is_deterministic_and_supports_local_pyodide(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = package_site(root / 'a')
            second = package_site(root / 'b')
            self.assertEqual(first, second)

            fake_pyodide = root / 'pyodide'
            fake_pyodide.mkdir()
            (fake_pyodide / 'pyodide.js').write_text('/* stub */')
            bundled = package_site(root / 'c', pyodide_dir=fake_pyodide)
            self.assertNotEqual(first, bundled)
            self.assertTrue((root / 'c' / bundled / 'pyodide' / 'pyodide.js').is_file())
            config = json.loads((root / 'c' / bundled / 'config.json').read_text())
            self.assertEqual(config, {'pyodide': './pyodide/'})


if __name__ == '__main__':
    unittest.main()
