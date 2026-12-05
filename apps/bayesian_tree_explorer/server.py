"""Serve a page for building a tree and inspecting its Bayesian max-backup posterior."""

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from agents.search.voi.bayesian_max_backup import Evaluation, Node, Noise, Settings, Tree, infer

PAGE = Path(__file__).with_name('index.html')
SETTINGS = Settings(Noise(shared_sd=.10, node_sd=.10))


def run_inference(nodes):
    tree = Tree(tuple(Node(tuple(n['children']), Evaluation(float(n['value']), tuple(map(float, n['logits']))))
                      for n in nodes))
    result = infer(tree, SETTINGS)
    if result.estimates is None:
        return {'error': result.status}
    return {'estimates': [{'mean': e.mean, 'sd': e.sd} for e in result.estimates]}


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
        nodes = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        try:
            body = run_inference(nodes)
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
