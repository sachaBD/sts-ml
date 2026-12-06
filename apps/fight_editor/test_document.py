"""A fights file survives open and save unchanged, and save never writes a start the simulator cannot build."""
import json
from pathlib import Path
import tempfile
import unittest

from .document import Document
from .server import JS_SAFE, view


class SaveContract(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        doc = Document()
        doc.add()
        doc.add()
        doc.rows[0]['extra'] = {'kept': True}
        self.path = self.dir / 'fights.jsonl'
        doc.save(self.path)

    def test_open_then_save_is_byte_identical(self):
        again = self.dir / 'again.jsonl'
        Document.open(self.path).save(again)
        self.assertEqual(again.read_bytes(), self.path.read_bytes())

    def test_open_rejects_legacy_start_rows(self):
        legacy = self.dir / 'legacy.jsonl'
        legacy.write_text(json.dumps({'fight_id': 'old', 'start': {}}) + '\n')
        with self.assertRaises(ValueError):
            Document.open(legacy)

    def test_save_refuses_unbuildable_starts_and_unasked_overwrites(self):
        before = self.path.read_bytes()
        doc = Document.open(self.path)
        with self.assertRaises(FileExistsError):
            doc.save(self.path)
        doc.edit(0, 'set_field', field='hp', value=0)
        with self.assertRaises(ValueError):
            doc.save(self.path, overwrite=True)
        self.assertEqual(self.path.read_bytes(), before)

    def test_page_receives_no_integer_javascript_would_round(self):
        def integers(value):
            if isinstance(value, dict):
                return [i for v in value.values() for i in integers(v)]
            if isinstance(value, list):
                return [i for v in value for i in integers(v)]
            return [value] if isinstance(value, int) else []
        page = json.loads(json.dumps(view(Document.open(self.path))))
        self.assertTrue(all(abs(i) < JS_SAFE for i in integers(page)))


if __name__ == '__main__':
    unittest.main()
