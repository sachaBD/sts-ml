"""Unified fight editor HTTP routes, card-art path matching, and start-to-turn synchronization invariants."""
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import unittest

from sts_lightspeed.enums import CARDS, ENCOUNTERS, RELICS

from .document import Document
from .server import handler


class StubArt:
    def labels(self):
        return {'BASH': {'color': 'red', 'kind': 'attack'}}

    def png(self, card):
        return b'\x89PNG\r\n\x1a\n' + card.encode()


class StubTurns:
    """Minimal deterministic turn builder for HTTP contract tests."""

    def build(self, start, turn=None):
        vajra = RELICS.index('VAJRA')
        lantern = RELICS.index('LANTERN')
        has_vajra = any(r['id'] == vajra for r in start['relics'])
        has_lantern = any(r['id'] == lantern for r in start['relics'])
        monsters = [{'hp': 40 + start['encounter'], 'max_hp': 40 + start['encounter'], 'block': 0,
                     'intent': f"M_{start['encounter']}", 'statuses': {}}]
        if turn is not None:
            if len(turn['monsters']) != len(monsters) or turn['monsters'][0]['intent'] != monsters[0]['intent']:
                raise ValueError('monster mismatch')
            built = turn
        else:
            statuses = {'STRENGTH': 1} if has_vajra else {}
            built = {
                'turn': 0,
                'player': {'hp': start['hp'], 'max_hp': start['max_hp'], 'block': 0,
                           'energy': 3 + int(has_lantern), 'statuses': statuses},
                'hand': [{'id': c['id'], 'upgraded': c['upgraded']} for c in start['deck'][:5]],
                'draw': [{'id': c['id'], 'upgraded': c['upgraded']} for c in start['deck'][5:]],
                'discard': [], 'exhaust': [],
                'monsters': monsters,
            }
        return {'turn': built, 'view': {'monsters': []}, 'intents': [], 'statuses': {'player': [], 'monster': []}}


class UnifiedServerContract(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        doc = Document()
        doc.add()
        doc.dirty = False
        self.server = ThreadingHTTPServer(('127.0.0.1', 0), handler(doc, StubArt(), self.dir, StubTurns()))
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

    def test_turn_edits_and_reset_keep_document_dirty_and_saved_turn_consistent(self):
        code, _, raw = self.fetch('/api/turn', {'fight': 0})
        self.assertEqual(code, 200)
        drawn = json.loads(raw)
        self.assertFalse(drawn['dirty'])
        self.assertFalse(drawn['saved_turn'])

        edited = dict(drawn['turn'], turn=2)
        code, _, raw = self.fetch('/api/turn', {'fight': 0, 'turn': edited})
        self.assertEqual(code, 200)
        saved = json.loads(raw)
        self.assertTrue(saved['dirty'])
        self.assertTrue(saved['saved_turn'])
        doc = json.loads(self.fetch('/api/document')[2])
        self.assertEqual(doc['fights'][0]['turn']['turn'], 2)

        path = self.dir / 'saved.jsonl'
        self.assertEqual(self.fetch('/api/save', {'path': str(path)})[0], 200)
        reopened = Document.open(path)
        self.assertEqual(reopened.rows[0]['turn']['turn'], 2)

        code, _, raw = self.fetch('/api/turn', {'fight': 0, 'reset': True})
        self.assertEqual(code, 200)
        reset = json.loads(raw)
        self.assertTrue(reset['dirty'])
        self.assertFalse(reset['saved_turn'])
        doc = json.loads(self.fetch('/api/document')[2])
        self.assertNotIn('turn', doc['fights'][0])

    def test_start_edits_propagate_into_saved_turn(self):
        drawn = json.loads(self.fetch('/api/turn', {'fight': 0})[2])['turn']
        edited = dict(drawn, turn=3)
        self.assertEqual(self.fetch('/api/turn', {'fight': 0, 'turn': edited})[0], 200)

        # HP and max HP sync
        doc = json.loads(self.fetch('/api/edit', {'fight': 0, 'op': 'set_field', 'args': {'field': 'hp', 'value': 42}})[2])
        self.assertEqual(doc['fights'][0]['turn']['player']['hp'], 42)
        self.assertEqual(doc['fights'][0]['turn']['turn'], 3)

        # Adding, upgrading, bottling, and removing a card keep the turn piles in sync
        pommel = CARDS.index('POMMEL_STRIKE')
        doc = json.loads(self.fetch('/api/edit', {'fight': 0, 'op': 'add_card', 'args': {'id': pommel, 'upgraded': False}})[2])
        self.assertIn({'id': pommel, 'upgraded': False}, doc['fights'][0]['turn']['draw'])

        idx = len(doc['fights'][0]['start']['deck']) - 1
        doc = json.loads(self.fetch('/api/edit', {'fight': 0, 'op': 'set_card', 'args': {'index': idx, 'upgraded': True, 'misc': 0}})[2])
        self.assertIn({'id': pommel, 'upgraded': True}, doc['fights'][0]['turn']['draw'])

        doc = json.loads(self.fetch('/api/edit', {'fight': 0, 'op': 'set_bottled', 'args': {'index': idx, 'bottled': True}})[2])
        self.assertIn({'id': pommel, 'upgraded': True}, doc['fights'][0]['turn']['hand'])

        doc = json.loads(self.fetch('/api/edit', {'fight': 0, 'op': 'remove_card', 'args': {'index': idx}})[2])
        all_cards = sum((doc['fights'][0]['turn'][p] for p in ('hand', 'draw', 'discard', 'exhaust')), [])
        self.assertNotIn({'id': pommel, 'upgraded': True}, all_cards)

        # Adding/removing relics applies their opening energy/status delta
        vajra = RELICS.index('VAJRA')
        lantern = RELICS.index('LANTERN')
        doc = json.loads(self.fetch('/api/edit', {'fight': 0, 'op': 'add_relic', 'args': {'id': vajra}})[2])
        self.assertEqual(doc['fights'][0]['turn']['player']['statuses'].get('STRENGTH'), 1)
        doc = json.loads(self.fetch('/api/edit', {'fight': 0, 'op': 'add_relic', 'args': {'id': lantern}})[2])
        self.assertEqual(doc['fights'][0]['turn']['player']['energy'], 4)
        relic_idx = next(i for i, r in enumerate(doc['fights'][0]['start']['relics']) if r['id'] == vajra)
        doc = json.loads(self.fetch('/api/edit', {'fight': 0, 'op': 'remove_relic', 'args': {'index': relic_idx}})[2])
        self.assertNotIn('STRENGTH', doc['fights'][0]['turn']['player']['statuses'])

        # Encounter change replaces monsters while preserving custom turn number and player state
        champ = ENCOUNTERS.index('CHAMP')
        doc = json.loads(self.fetch('/api/edit', {'fight': 0, 'op': 'set_field', 'args': {'field': 'encounter', 'value': champ}})[2])
        self.assertEqual(doc['fights'][0]['turn']['monsters'][0]['intent'], f'M_{champ}')
        self.assertEqual(doc['fights'][0]['turn']['turn'], 3)
        self.assertEqual(doc['fights'][0]['turn']['player']['hp'], 42)


if __name__ == '__main__':
    unittest.main()
