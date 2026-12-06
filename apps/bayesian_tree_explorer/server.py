"""Serve a page for building a tree and inspecting its Bayesian max-backup posterior."""

from dataclasses import asdict
import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from agents.search.voi.bayesian_grid import infer_grid_posterior
from agents.search.voi.bayesian_max_backup import ActionNode, Evaluation, Node, Noise, Settings, Tree

PAGE = Path(__file__).with_name('index.html')


def run_inference(request):
    def state(n):
        evaluation = None if n['value'] is None else Evaluation(float(n['value']), tuple(map(float, n['logits'])))
        if 'actions' not in n:
            return Node(tuple(n['children']), evaluation)
        # An action with several outcomes, or flagged chance, is a set of sampled worlds.
        chance = n.get('chance') or [len(outcomes) > 1 for outcomes in n['actions']]
        return Node(evaluation=evaluation, actions=tuple(ActionNode(*outcomes, chance=bool(flag))
                                                         for outcomes, flag in zip(n['actions'], chance, strict=True)))

    tree = Tree(tuple(map(state, request['nodes'])))
    s = request['settings']
    settings = Settings(Noise(float(s['shared_sd']), float(s['node_sd'])), float(s['logit_gap_scale']),
                        float(s['gap_sd']), float(s['world_sd']))
    start = time.perf_counter()
    posterior = infer_grid_posterior(tree, settings, value_bins=int(s['bins']), keep_distributions=True)
    distributions = posterior.distributions
    return {'seconds': time.perf_counter() - start, 'grid': distributions.values, 'log_odds': distributions.log_odds,
            'estimates': [asdict(e) | {'mass': mass} for e, mass in zip(posterior.states, distributions.states)],
            'actions': [[asdict(e) | {'mass': mass} for e, mass in zip(row, masses)]
                        for row, masses in zip(posterior.actions, distributions.actions)]}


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
        except (ValueError, KeyError, TypeError, FloatingPointError) as error:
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
