"""Serve the one-page VOI explainer and rerun fixed recorded positions."""
import argparse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from itertools import islice
import json
from pathlib import Path
from threading import BoundedSemaphore
from urllib.parse import parse_qs, urlsplit

from apps.voi_explorer.api import inspect_decision
from apps.voi_explorer.inspection import settings

DIRECTORY = Path(__file__).resolve().parent
RUNS = DIRECTORY.parents[2] / 'runs'
RECORDINGS = RUNS / 'voi-inspection-745fbec'
CORPUS = RUNS / 'benchmark/act2-other-bosses-full-corpus-v1'
MODEL = RUNS / 'benchmark/unified-filter/cpu-model'
PRESETS = {'automaton-0': 'Bronze Automaton · Deck 1',
           'automaton-2': 'Bronze Automaton · Deck 2', 'collector-0': 'Collector'}


def load_presets():
    result = {}
    for key, name in PRESETS.items():
        boss, i = key.split('-')
        with (CORPUS / boss / 'frozen/validation.jsonl').open() as listing:
            source = json.loads(next(islice(listing, int(i), None)))
        decisions = []
        for path in sorted(RECORDINGS.glob(f'{key}-*.json')):
            data = json.loads(path.read_text())
            if data['fight_id'] != source['fight_id']:
                raise ValueError(f'Wrong start for {path.name}')
            decisions.append(data)
        if not decisions:
            raise ValueError(f'No recorded decisions for {key} in {RECORDINGS}')
        result[key] = (name, source['state'], decisions)
    return result


def view(report):
    return dict(turn=report['turn'], step=report['step'], settings=report['settings'],
                frames=[dict(rows=f['rows'], selected=f['selected'], move=f['state']['move'],
                             tree=f['state']['tree'], spent=f['state']['spent'],
                             scales=f['state']['scales'], weights=f['state']['weights'])
                        for f in report['frames']])


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args):
        super().__init__(*args, directory=str(DIRECTORY))

    def send_json(self, data, status=200):
        payload = json.dumps(data, allow_nan=False).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def decision(self, key, position):
        _, start, decisions = self.server.presets[key]
        index = int(position)
        if not 0 <= index < len(decisions):
            raise ValueError('Unknown decision')
        return start, decisions[index]

    def do_GET(self):
        url = urlsplit(self.path)
        if url.path == '/api/fights':
            self.send_json([dict(id=key, name=name, decisions=[
                dict(turn=d['report']['turn'], step=d['report']['step']) for d in decisions])
                for key, (name, _, decisions) in self.server.presets.items()])
        elif url.path == '/api/replay':
            try:
                args = parse_qs(url.query)
                _, data = self.decision(args['fight'][0], args['decision'][0])
                self.send_json(view(data['report']))
            except (KeyError, ValueError):
                self.send_json(dict(error='Unknown fight or decision'), 400)
        else:
            super().do_GET()

    def send_head(self):
        if urlsplit(self.path).path in ('/', '/index.html', '/style.css', '/panels.js', '/explainer.js', '/equations.js'):
            return super().send_head()
        self.send_error(404)
        return None

    def do_POST(self):
        if self.path != '/api/recompute':
            self.send_error(404)
            return
        if not self.server.live_slot.acquire(blocking=False):
            self.send_json(dict(error='Search is busy. Try again.'), 503)
            return
        try:
            size = int(self.headers.get('Content-Length', 0))
            if not 0 < size <= 4096 or self.headers.get_content_type() != 'application/json':
                raise ValueError('Invalid request')
            request = json.loads(self.rfile.read(size))
            start, data = self.decision(request['fight'], request['decision'])
            config = settings(dict(data['report']['settings'], **request['settings']))
            if config['scorer_mode'] != 'cold' or config['budget'] > 64 or config['shortlist'] > 10:
                raise ValueError('Use the analytical scorer, a budget of at most 64 and a shortlist of at most 10')
            report = inspect_decision(start, model=MODEL, moves=data['prefix'], settings=config, detail='full')
            self.send_json(view(report))
        except (ValueError, KeyError, TypeError, OverflowError) as error:
            self.send_json(dict(error=str(error)), 400)
        except (RuntimeError, OSError) as error:
            self.log_error('%s', error)
            self.send_json(dict(error='Native search failed; see the server log.'), 502)
        finally:
            self.server.live_slot.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8005)
    args = parser.parse_args()
    try:
        presets = load_presets()
    except (OSError, ValueError) as error:
        parser.error(str(error))
    with ThreadingHTTPServer((args.host, args.port), Handler) as server:
        server.presets = presets
        server.live_slot = BoundedSemaphore(1)
        print(f'VOI explainer: http://{args.host}:{server.server_port}/', flush=True)
        server.serve_forever()


if __name__ == '__main__':
    main()
