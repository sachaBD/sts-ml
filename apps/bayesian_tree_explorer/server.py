"""Serve a page for building a tree and inspecting its Bayesian max-backup posterior."""

import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from agents.search.voi.bayesian_max_backup import Evaluation, Node, Noise, Settings, Tree, infer

PAGE = Path(__file__).with_name('index.html')


def run_inference(request):
    nodes = tuple(
        Node(tuple(node['children']),
             None if node['evaluation'] is None
             else Evaluation(float(node['evaluation']['value']), tuple(map(float, node['evaluation']['logits']))))
        for node in request['nodes'])
    s = request['settings']
    settings = Settings(Noise(float(s['shared_sd']), float(s['node_sd'])), float(s['logit_gap_scale']),
                        float(s['gap_sd']), float(s['tolerance']))
    start = time.perf_counter()
    result = infer(Tree(nodes), settings)
    return {
        'status': result.status,
        'subdivisions': result.subdivisions,
        'seconds': time.perf_counter() - start,
        'estimates': None if result.estimates is None else [{'mean': e.mean, 'sd': e.sd} for e in result.estimates],
    }


class Handler(BaseHTTPRequestHandler):
    def send(self, code, body, content_type):
        self.send_response(code)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.send(200, PAGE.read_bytes(), 'text/html; charset=utf-8')

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        try:
            code, body = 200, run_inference(request)
        except (ValueError, KeyError, TypeError) as error:
            code, body = 400, {'error': str(error)}
        self.send(code, json.dumps(body).encode(), 'application/json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='0.0.0.0')
    parser.add_argument('--port', type=int, default=8008)
    args = parser.parse_args()
    print(f'http://{args.host}:{args.port}', flush=True)
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == '__main__':
    main()
