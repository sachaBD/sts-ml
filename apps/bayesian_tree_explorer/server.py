"""Serve a page for building a tree and inspecting its Bayesian max-backup posterior."""

import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from agents.search.voi.bayesian_max_backup import Evaluation, Node, Noise, Settings, Tree, infer

PAGE = Path(__file__).with_name('index.html')


def run_inference(request):
    tree = Tree(tuple(Node(tuple(n['children']), None if n['value'] is None
                           else Evaluation(float(n['value']), tuple(map(float, n['logits']))))
                      for n in request['nodes']))
    s = request['settings']
    settings = Settings(Noise(float(s['shared_sd']), float(s['node_sd'])), float(s['logit_gap_scale']),
                        float(s['gap_sd']), float(s['tolerance']))
    start = time.perf_counter()
    result = infer(tree, settings)
    seconds = time.perf_counter() - start
    if result.estimates is None:
        return {'error': f'{result.status} after {result.subdivisions} subdivisions'}
    return {'seconds': seconds, 'estimates': [{'mean': e.mean, 'sd': e.sd} for e in result.estimates]}


class Handler(BaseHTTPRequestHandler):
    def send(self, body, content_type):
        self.send_response(200)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.send(PAGE.read_bytes(), 'text/html; charset=utf-8')

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        try:
            body = run_inference(request)
        except (ValueError, KeyError, TypeError) as error:
            body = {'error': str(error)}
        self.send(json.dumps(body).encode(), 'application/json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='0.0.0.0')
    parser.add_argument('--port', type=int, default=8008)
    args = parser.parse_args()
    print(f'http://{args.host}:{args.port}', flush=True)
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == '__main__':
    main()
