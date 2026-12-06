"""Unified CombatState editor HTTP routes, 64-bit seed preservation, and pre-combat/live turn invariants."""
import copy
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import unittest

from sts_lightspeed.enums import CARDS, ENCOUNTERS

from .document import Document
from .server import JS_SAFE, handler


class StubArt:
    def labels(self):
        return {'BASH': {'color': 'red', 'kind': 'attack'}}

    def png(self, card):
        return b'\x89PNG\r\n\x1a\n' + card.encode()


class StubTurns:
    """Minimal deterministic CombatState evaluator for HTTP contract tests."""

    def build(self, state):
        out = copy.deepcopy(state)
        monsters = [{'hp': 40 + out['encounter'], 'max_hp': 40 + out['encounter'], 'block': 0,
                     'intent': f"M_{out['encounter']}", 'statuses': {}}]
        if out['turn'] is None:
            out['turn'] = 0
            out['cards']['hand'] = out['cards']['draw'][:5]
            out['cards']['draw'] = out['cards']['draw'][5:]
            out['monsters'] = monsters
        else:
            if len(out['monsters']) != len(monsters) or out['monsters'][0]['intent'] != monsters[0]['intent']:
                raise ValueError('monster mismatch')
        return {'state': out, 'view': {'monsters': []}, 'intents': [], 'statuses': {'player': [], 'monster': []}}


class UnifiedServerContract(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.doc = Document()
        self.doc.add()
        self.doc.dirty = False
        self.server = ThreadingHTTPServer(('127.0.0.1', 0), handler(self.doc, StubArt(), self.dir, StubTurns()))
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def fetch(self, path, body=None):
        conn = HTTPConnection('127.0.0.1', self.server.server_port, timeout=5)
        try:
            data = None if body is None else json.dumps(body).encode()
            headers = {} if data is None else {'Content-Type': 'application/json', 'Content-Length': str(len(data))}
            conn.request('GET' if data is None else 'POST', path, body=data, headers=headers)
            resp = conn.getresponse()
            return resp.status, resp.headers.get_content_type(), resp.read()
        finally:
            conn.close()

    def test_single_page_and_assets_without_legacy_turn_route(self):
        code, ctype, body = self.fetch('/')
        self.assertEqual((code, ctype), (200, 'text/html'))
        self.assertIn(b'/editor.js', body)
        self.assertEqual(self.fetch('/turn')[0], 404)
        for asset, kind in (('/editor.css', 'text/css'), ('/editor.js', 'text/javascript')):
            code, ctype, body = self.fetch(asset)
            self.assertEqual((code, ctype), (200, kind))
            self.assertGreater(len(body), 0)

    def test_card_art_route_requires_prefix_and_png_suffix(self):
        code, ctype, body = self.fetch('/art/cards/BASH.png')
        self.assertEqual((code, ctype), (200, 'image/png'))
        self.assertTrue(body.startswith(b'\x89PNG'))
        for bad in ('/BASH', '/BASH.png', '/art/cards/BASH', '/art/cards/MISSING.png'):
            self.assertEqual(self.fetch(bad)[0], 404)

    def test_live_turn_preserves_64bit_seed_and_reset_returns_to_precombat(self):
        original_seed = self.doc.rows[0]['state']['seed']
        code, _, raw = self.fetch('/api/turn', {'fight': 0})
        self.assertEqual(code, 200)
        drawn = json.loads(raw)
        self.assertFalse(drawn['dirty'])
        self.assertFalse(drawn['live'])
        if abs(original_seed) >= JS_SAFE:
            self.assertIsInstance(drawn['state']['seed'], str)

        edited = dict(drawn['state'], turn=2)
        edited['player']['hp'] = 44
        code, _, raw = self.fetch('/api/turn', {'fight': 0, 'state': edited})
        self.assertEqual(code, 200)
        saved = json.loads(raw)
        self.assertTrue(saved['dirty'])
        self.assertTrue(saved['live'])
        self.assertEqual(self.doc.rows[0]['state']['seed'], original_seed)
        self.assertEqual(self.doc.rows[0]['state']['turn'], 2)

        path = self.dir / 'saved.jsonl'
        self.assertEqual(self.fetch('/api/save', {'path': str(path)})[0], 200)
        reopened = Document.open(path)
        self.assertEqual(reopened.rows[0]['state']['seed'], original_seed)
        self.assertEqual(reopened.rows[0]['state']['turn'], 2)
        self.assertEqual(reopened.rows[0]['state']['player']['hp'], 44)

        code, _, raw = self.fetch('/api/turn', {'fight': 0, 'reset': True})
        self.assertEqual(code, 200)
        reset = json.loads(raw)
        self.assertTrue(reset['dirty'])
        self.assertFalse(reset['live'])
        self.assertIsNone(self.doc.rows[0]['state']['turn'])
        self.assertIsNone(self.doc.rows[0]['state']['monsters'])

    def test_state_edits_work_directly_on_live_state_and_refresh_monsters_on_encounter_change(self):
        drawn = json.loads(self.fetch('/api/turn', {'fight': 0})[2])['state']
        edited = dict(drawn, turn=3)
        self.assertEqual(self.fetch('/api/turn', {'fight': 0, 'state': edited})[0], 200)

        # Direct player HP & card edits operate on the single state object
        doc = json.loads(self.fetch('/api/edit', {'fight': 0, 'op': 'set_field', 'args': {'field': 'hp', 'value': 42}})[2])
        self.assertEqual(doc['fights'][0]['state']['player']['hp'], 42)
        self.assertEqual(doc['fights'][0]['state']['turn'], 3)

        pommel = CARDS.index('POMMEL_STRIKE')
        doc = json.loads(self.fetch('/api/edit', {'fight': 0, 'op': 'add_card', 'args': {'id': pommel, 'upgraded': True}})[2])
        self.assertIn({'id': pommel, 'upgraded': True, 'misc': 0}, doc['fights'][0]['state']['cards']['draw'])

        # Encounter change refreshes monsters while keeping turn number and player state
        champ = ENCOUNTERS.index('CHAMP')
        doc = json.loads(self.fetch('/api/edit', {'fight': 0, 'op': 'set_field', 'args': {'field': 'encounter', 'value': champ}})[2])
        self.assertEqual(doc['fights'][0]['state']['monsters'][0]['intent'], f'M_{champ}')
        self.assertEqual(doc['fights'][0]['state']['turn'], 3)
        self.assertEqual(doc['fights'][0]['state']['player']['hp'], 42)


if __name__ == '__main__':
    unittest.main()
