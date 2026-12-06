"""Unified combat state editor.  .venv/bin/python -m apps.fight_editor [FIGHTS.jsonl] [--port 8750]

The server holds the open document; the page only renders it and sends edits, so 64-bit seeds never pass
through JavaScript numbers on their way back to disk."""
import argparse
import copy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
from urllib.parse import parse_qs, urlsplit

from sts_lightspeed.enums import CARDS, ENCOUNTERS, POTIONS, RELICS

from environments.combat.state_edits import PLAYER_SCALARS, ROOMS, SCALARS, edit, problems

from .card_art import CardArt
from .document import Document
from .start_url import from_query, to_query
from .turns import EXECUTABLE, TurnBuilder

PAGE = Path(__file__).with_name('editor.html')
ASSETS = {'/editor.js': 'text/javascript; charset=utf-8', '/editor.css': 'text/css; charset=utf-8'}
RUNS = Path(__file__).resolve().parents[2] / 'runs'
GAME_JAR = Path('/mnt/c/Program Files (x86)/Steam/steamapps/common/SlayTheSpire/desktop-1.0.jar')
CATALOG = dict(cards=CARDS, relics=RELICS, potions=POTIONS, encounters=ENCOUNTERS, rooms=ROOMS,
               scalars=SCALARS + PLAYER_SCALARS)
JS_SAFE = 2 ** 53
FIGHT_OPS = ('add', 'duplicate', 'delete', 'rename')
MONSTER_FIELDS = ('encounter', 'ascension', 'burning_elite_buff')


def for_javascript(value):
    """value with integers JavaScript cannot hold exactly as strings."""
    if isinstance(value, dict):
        return {k: for_javascript(v) for k, v in value.items()}
    if isinstance(value, list):
        return [for_javascript(v) for v in value]
    if isinstance(value, int) and not isinstance(value, bool) and abs(value) >= JS_SAFE:
        return str(value)
    return value


def view(doc, **extra):
    fights = []
    for row in doc.rows:
        found = problems(row['state'])
        fights.append(dict(row, state=for_javascript(row['state']), problems=found,
                           query=None if found else to_query(row)))
    return dict(path=str(doc.path or ''), dirty=doc.dirty, **extra, fights=fights)


def listing(directory):
    """directory's visible subdirectories and fights files."""
    directory = directory.resolve()
    entries = [p for p in directory.iterdir() if not p.name.startswith('.') and (p.is_dir() or p.suffix == '.jsonl')]
    entries.sort(key=lambda p: (not p.is_dir(), p.name.lower()))
    return dict(dir=str(directory), parent=str(directory.parent),
                entries=[dict(name=p.name, path=str(p), dir=p.is_dir()) for p in entries])


def edit_fight(doc, turns, fight, op, args):
    """Apply a CombatState edit; refresh monsters if a live state changes encounter, ascension, or elite buff."""
    doc.edit(fight, op, **args)
    state = doc.rows[fight]['state']
    if state['turn'] is not None and op == 'set_field' and args.get('field') in MONSTER_FIELDS and not problems(state):
        fresh = turns.build(edit(state, 'to_precombat'))['state']
        state['monsters'] = fresh['monsters']
        doc.set_state(fight, turns.build(state)['state'])


def turn(doc, turns, fight, state=None, reset=False):
    """Evaluate the fight as a live turn: drawn turn 0 if pre-combat, or with `state` validated and saved."""
    row = doc.rows[fight]
    if reset:
        doc.reset_turn(fight)
    target = row['state']
    if state is not None:
        # Preserve exact 64-bit RNG state from the server document; JS never holds 64-bit integers.
        candidate = copy.deepcopy(state)
        for key in ('seed', 'misc_rng', 'potion_rng'):
            candidate[key] = copy.deepcopy(row['state'][key])
        target = candidate
    built = turns.build(target)
    if state is not None:
        doc.set_state(fight, built['state'])
    return dict(built, state=for_javascript(built['state']), dirty=doc.dirty, live=row['state']['turn'] is not None)


def handler(doc, art, runs, turns):
    catalog = dict(CATALOG, card_art=art.labels() if art else {})
    doc_lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlsplit(self.path)
            if url.path == '/':
                self.reply(200, PAGE.read_bytes(), 'text/html; charset=utf-8')
            elif url.path in ASSETS:
                self.reply(200, PAGE.with_name(url.path[1:]).read_bytes(), ASSETS[url.path])
            elif url.path == '/api/catalog':
                self.json(200, catalog)
            elif art and url.path.startswith('/art/cards/') and url.path.endswith('.png'):
                card = url.path.removeprefix('/art/cards/').removesuffix('.png')
                if card in catalog['card_art']:
                    self.reply(200, art.png(card), 'image/png', cache='max-age=86400')
                else:
                    self.json(404, dict(error='not found'))
            elif url.path == '/api/document':
                with doc_lock:
                    payload = view(doc)
                self.json(200, payload)
            elif url.path == '/api/files':
                directory = parse_qs(url.query).get('dir', [runs])[0]
                try:
                    self.json(200, listing(Path(directory)))
                except OSError as e:
                    self.json(400, dict(error=f'{type(e).__name__}: {e}'))
            else:
                self.json(404, dict(error='not found'))

        def do_POST(self):
            nonlocal doc
            try:
                size = int(self.headers.get('Content-Length') or 0)
                body = json.loads(self.rfile.read(size) or '{}')
            except (ValueError, json.JSONDecodeError) as e:
                return self.json(400, dict(error=f'{type(e).__name__}: {e}'))
            extra = {}
            with doc_lock:
                try:
                    match self.path:
                        case '/api/open':
                            doc = Document.open(body['path'])
                        case '/api/new':
                            doc = Document()
                            doc.add()
                        case '/api/save':
                            doc.save(body['path'], body.get('overwrite', False))
                        case '/api/edit':
                            edit_fight(doc, turns, body['fight'], body['op'], body.get('args', {}))
                        case '/api/url':
                            extra['selected'] = doc.adopt(from_query(body['query'], doc.starter()))
                        case '/api/fights' if body['op'] in FIGHT_OPS:
                            getattr(doc, body['op'])(**body.get('args', {}))
                        case '/api/turn':
                            return self.json(200, turn(doc, turns, **body))
                        case _:
                            return self.json(404, dict(error='not found'))
                except FileExistsError as e:
                    return self.json(409, dict(error=f'exists: {e}'))
                except (KeyError, IndexError, TypeError, ValueError, OSError, RuntimeError) as e:
                    return self.json(400, dict(error=f'{type(e).__name__}: {e}'))
                payload = view(doc, **extra)
            self.json(200, payload)

        def json(self, code, value):
            self.reply(code, json.dumps(value).encode(), 'application/json')

        def reply(self, code, body, kind, cache='no-cache'):
            self.send_response(code)
            self.send_header('Content-Type', kind)
            self.send_header('Cache-Control', cache)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('fights', nargs='?', type=Path, help='JSONL of {fight_id, state}; a starter fight if omitted')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8750)
    parser.add_argument('--runs', type=Path, default=RUNS, help='where Browse… starts')
    parser.add_argument('--game-jar', type=Path, default=GAME_JAR, help="the game's desktop-1.0.jar, for card art")
    parser.add_argument('--turn-builder', type=Path, default=EXECUTABLE, help='the fight_editor_turn binary, for the Turn tab')
    args = parser.parse_args()
    art = CardArt(args.game_jar) if args.game_jar.is_file() else None
    if not art:
        print(f'no card art: {args.game_jar} not found', flush=True)
    doc = Document.open(args.fights) if args.fights else Document()
    if not args.fights:
        doc.add()
    with ThreadingHTTPServer((args.host, args.port), handler(doc, art, args.runs, TurnBuilder(args.turn_builder))) as server:
        print(f'http://{args.host}:{args.port}/', flush=True)
        server.serve_forever()
