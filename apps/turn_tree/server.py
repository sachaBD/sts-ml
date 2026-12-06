"""Turn tree: grow a search tree from a fight's turn, stepped by the browser WASM simulator and valued by a combat
network running in the browser.  .venv/bin/python -m apps.turn_tree [--port 8012]

The server only hands out files: the page, the WASM build, ONNX Runtime Web, combat model exports and fights files
under --runs; and it runs the Bayesian max backup (apps/bayesian_tree_explorer) over the tree the page sends."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import tomllib
from urllib.parse import parse_qs, unquote, urlsplit

from google.protobuf.message import DecodeError
import onnx
from sts_lightspeed.enums import ENCOUNTERS

from agents.combat.nn.web_model import web_manifest
from apps.bayesian_tree_explorer.infer import run_inference
from apps.fight_editor.server import listing

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
COMBAT_ENCODINGS = ('entity', 'inventory_v1')
TYPES = {'.html': 'text/html; charset=utf-8', '.js': 'text/javascript', '.mjs': 'text/javascript',
         '.wasm': 'application/wasm', '.json': 'application/json', '.onnx': 'application/octet-stream',
         '.data': 'application/octet-stream'}


def half_precision(graph):
    """Whether the ONNX graph casts to float16, which ONNX Runtime Web's CPU backend cannot run."""
    model = onnx.load(graph, load_external_data=False)
    return any(node.op_type == 'Cast' and any(a.name == 'to' and a.i == onnx.TensorProto.FLOAT16 for a in node.attribute)
               for node in model.graph.node)


def combat_models(runs):
    """Directories under runs holding a combat network with a float32 CPU export, newest first, relative to runs."""
    found = []
    for spec in runs.glob('**/network.toml'):
        try:
            network = tomllib.loads(spec.read_text())
            if network.get('encoding') not in COMBAT_ENCODINGS or 'cpu' not in network:
                continue
            if half_precision(spec.parent / network['cpu']['file']):
                continue
        except (OSError, tomllib.TOMLDecodeError, DecodeError):
            continue
        found.append((spec.stat().st_mtime, spec.parent.relative_to(runs).as_posix()))
    return [dict(path=path, mtime=mtime) for mtime, path in sorted(found, reverse=True)]


def fights(path):
    """A fights file's rows: each CombatState as JSON text (its 64-bit seeds stay exact) and whether it is a live turn."""
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    return [dict(fight_id=row['fight_id'], encounter=ENCOUNTERS[row['state']['encounter']],
                 state_json=json.dumps(row['state']), live=row['state'].get('turn') is not None) for row in rows]


def inside(base, relative):
    """base/relative, refusing paths that leave base."""
    path = (base / relative).resolve()
    if not path.is_relative_to(base.resolve()):
        raise PermissionError(relative)
    return path


def handler(runs, wasm, ort):
    files = {'/': HERE / 'index.html', '/worker.js': HERE / 'worker.js', '/turn_tree.js': wasm / 'turn_tree.js',
             '/turn_tree.wasm': wasm / 'turn_tree.wasm', '/runtime/runtime.js': ROOT / 'infra/inference/web/runtime.js'}
    for name in ('ort.wasm.min.js', 'ort-wasm-simd-threaded.mjs', 'ort-wasm-simd-threaded.wasm'):
        files[f'/runtime/{name}'] = ort / name

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlsplit(self.path)
            query = parse_qs(url.query)
            try:
                if url.path in files:
                    self.file(files[url.path])
                elif url.path == '/api/models':
                    self.json(200, combat_models(runs))
                elif url.path.startswith('/models/'):
                    model, _, name = unquote(url.path.removeprefix('/models/')).rpartition('/')
                    directory = inside(runs, model)
                    if name == 'web-model.json':
                        self.json(200, web_manifest(directory))
                    else:
                        self.file(inside(directory, name))
                elif url.path == '/api/files':
                    self.json(200, listing(Path(query.get('dir', [runs])[0])))
                elif url.path == '/api/fights':
                    self.json(200, fights(query['path'][0]))
                else:
                    self.json(404, dict(error='not found'))
            except (OSError, KeyError, ValueError) as e:
                self.json(400, dict(error=f'{type(e).__name__}: {e}'))

        def do_POST(self):
            if self.path != '/api/backup':
                return self.json(404, dict(error='not found'))
            request = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            try:
                self.json(200, run_inference(request))
            except (ValueError, KeyError, TypeError, FloatingPointError) as e:
                self.json(400, dict(error=str(e)))

        def file(self, path):
            if not path.is_file():
                return self.json(404, dict(error=f'missing {path}'))
            self.reply(200, path.read_bytes(), TYPES.get(path.suffix, 'application/octet-stream'))

        def json(self, code, value):
            self.reply(code, json.dumps(value).encode(), 'application/json')

        def reply(self, code, body, kind):
            self.send_response(code)
            self.send_header('Content-Type', kind)
            self.send_header('Cache-Control', 'no-cache')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8012)
    parser.add_argument('--runs', type=Path, default=ROOT / 'runs', help='where models and fights files are found')
    parser.add_argument('--wasm', type=Path, default=ROOT / 'build/turn-tree-wasm', help='the turn_tree WASM build')
    parser.add_argument('--ort', type=Path, default=ROOT / 'build/ort',
                        help='ONNX Runtime Web: ort.wasm.min.js, ort-wasm-simd-threaded.{mjs,wasm}')
    args = parser.parse_args()
    with ThreadingHTTPServer((args.host, args.port), handler(args.runs.resolve(), args.wasm, args.ort)) as server:
        print(f'http://{args.host}:{args.port}/', flush=True)
        server.serve_forever()
