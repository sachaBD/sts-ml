"""Unified fight editor HTTP routes, card-art path matching, and turn save/reset state invariants."""
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import unittest

from .document import Document
from .server import handler


class StubArt:
    def labels(self):
        return {'BASH': {'color': 'red', 'kind': 'attack'}}

    def png(self, card):
        return b'\x89PNG\r\n\x1a\n' + card.encode()


class StubTurns:
    def build(self, start, turn=None):
        built = turn if turn is not None else {
            'turn': 0,
            'player': {'hp': start['hp'], 'max_hp': start['max_hp'], 'block': 0, 'energy': 3, 'statuses': {}},
            'hand': [], 'draw': [], 'discard': [], 'exhaust': [],
            'monsters': [],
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

    def test_unified_page_and_assets_served_on_root_and_legacy_turn_path(self):
        root_code, root_type, root_body = self.fetch('/')
        turn_code, turn_type, turn_body = self.fetch('/turn?fight=0')
        self.assertEqual((root_code, root_type), (200, 'text/html'))
        self.assertEqual((turn_code, turn_type, turn_body), (root_code, root_type, root_body))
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


if __name__ == '__main__':
    unittest.main()
