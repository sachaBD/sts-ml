import gzip
from functools import partial
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path
import tempfile
from threading import Thread
import unittest

from .package_web import prepare_assets
from .serve_web import Handler


class WebAssetsTest(unittest.TestCase):
    def test_version_tracks_content_and_negotiates_compression(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / 'index.html').write_text('page')
            contents = b'wasm' * 4096

            def stage(name, data):
                source = directory / name
                source.mkdir()
                (source / 'model.wasm').write_bytes(data)
                return prepare_assets(source)

            version = stage('first', contents)
            different_version = stage('changed', contents + b'x')
            self.assertNotEqual(version, different_version)
            with ThreadingHTTPServer(('127.0.0.1', 0), partial(Handler, directory=directory)) as server:
                thread = Thread(target=server.serve_forever)
                thread.start()
                try:
                    self.check_headers(server.server_port, f'/{version}/model.wasm', contents)
                finally:
                    server.shutdown()
                    thread.join()

    def check_headers(self, port, path, contents):
        client = HTTPConnection('127.0.0.1', port, timeout=5)
        for accept, use_gzip in [('br, gzip', True), ('gzip;q=0, *;q=1', False), ('identity', False)]:
            client.request('GET', path, headers={'Accept-Encoding': accept})
            response = client.getresponse()
            self.assertEqual(response.status, 200)
            self.assertEqual(response.getheader('Vary'), 'Accept-Encoding')
            self.assertEqual(response.getheader('Content-Type'), 'application/wasm')
            self.assertIn('immutable', response.getheader('Cache-Control'))
            self.assertEqual(response.getheader('Content-Encoding'), 'gzip' if use_gzip else None)
            body = response.read()
            self.assertEqual(gzip.decompress(body) if use_gzip else body, contents)
        client.request('GET', '/')
        response = client.getresponse()
        self.assertEqual(response.getheader('Cache-Control'), 'no-cache')
        self.assertEqual(response.read(), b'page')
        client.close()
