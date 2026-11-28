"""Serve the static VOI site with optional precompressed assets and cache headers."""
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re


class Handler(SimpleHTTPRequestHandler):
    def send_head(self):
        self.original_type = None
        self.compressed = False
        self.vary_encoding = False
        self.immutable = False
        return super().send_head()

    def translate_path(self, path):
        original = super().translate_path(path)
        relative = Path(original).relative_to(self.directory)
        self.immutable = len(relative.parts) > 1 and bool(re.fullmatch(r'assets-[0-9a-f]{24}', relative.parts[0]))
        self.vary_encoding = Path(original + '.gz').is_file() and Path(original).is_file()
        if self.vary_encoding and self.accepts_gzip():
            self.compressed = True
            self.original_type = super().guess_type(original)
            return original + '.gz'
        return original

    def accepts_gzip(self):
        quality = {}
        for item in self.headers.get('Accept-Encoding', '').lower().split(','):
            name, _, parameter = item.partition(';')
            try:
                quality[name.strip()] = float(parameter.strip().removeprefix('q=')) if parameter else 1
            except ValueError:
                continue
        return quality.get('gzip', quality.get('*', 0)) > 0

    def guess_type(self, path):
        # The encoded representation keeps the uncompressed media type.
        return self.original_type or super().guess_type(path)

    def send_response(self, code, message=None):
        super().send_response(code, message)
        if code in (200, 304):
            if self.vary_encoding:
                self.send_header('Vary', 'Accept-Encoding')
            if self.compressed:
                self.send_header('Content-Encoding', 'gzip')
            self.send_header('Cache-Control', 'public, max-age=31536000, immutable' if self.immutable else 'no-cache')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8010)
    args = parser.parse_args()
    if not (args.directory / 'index.html').is_file():
        parser.error('not a packaged site (missing index.html)')
    with ThreadingHTTPServer((args.host, args.port), partial(Handler, directory=args.directory.resolve())) as server:
        print(f'VOI explorer: http://{args.host}:{server.server_port}/', flush=True)
        server.serve_forever()


if __name__ == '__main__':
    main()
