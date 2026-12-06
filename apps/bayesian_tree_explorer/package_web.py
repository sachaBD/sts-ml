"""Stage a static browser build of the Bayesian tree explorer powered by Pyodide."""

import argparse
import gzip
from hashlib import file_digest, sha256
import json
from pathlib import Path
from shutil import copy2, copytree
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[2]
APP = Path(__file__).resolve().parent
RUNTIME_MARKER = '<!-- browser runtime -->'
DEFAULT_PYODIDE_URL = 'https://cdn.jsdelivr.net/pyodide/v0.29.3/full/'
PYTHON_SOURCES = (
    'agents/search/bayesian_tree/bayesian_max_backup.py',
    'agents/search/bayesian_tree/bayesian_world_backup.py',
    'agents/search/bayesian_tree/bayesian_grid.py',
    'agents/search/bayesian_tree/bayesian_gaussian.py',
    'apps/bayesian_tree_explorer/infer.py',
)


def prepare_assets(directory: Path) -> str:
    digest = sha256()
    for path in sorted(p for p in directory.rglob('*') if p.is_file()):
        with path.open('rb') as source:
            digest.update(path.relative_to(directory).as_posix().encode() + b'\0')
            digest.update(file_digest(source, 'sha256').digest())
        if path.suffix in {'.wasm', '.data', '.js', '.mjs', '.json'} and path.stat().st_size >= 1024:
            data = path.read_bytes()
            packed = gzip.compress(data, compresslevel=6, mtime=0)
            if len(packed) < 0.95 * len(data):
                path.with_name(path.name + '.gz').write_bytes(packed)
    versioned = directory.with_name('assets-' + digest.hexdigest()[:24])
    directory.rename(versioned)
    return versioned.name


def package_site(out: Path, *, pyodide_dir: Path | None = None,
                 pyodide_url: str = DEFAULT_PYODIDE_URL) -> str:
    out.mkdir(parents=True, exist_ok=False)
    assets = out / 'assets'
    assets.mkdir()
    for filename in ('web.js', 'web_worker.js'):
        copy2(APP / filename, assets)
    if pyodide_dir is not None:
        copytree(pyodide_dir, assets / 'pyodide')
        pyodide_config = './pyodide/'
    else:
        pyodide_config = pyodide_url.rstrip('/') + '/'
    (assets / 'config.json').write_text(json.dumps({'pyodide': pyodide_config}))
    with ZipFile(assets / 'python.zip', 'w', ZIP_DEFLATED) as archive:
        for relative in PYTHON_SOURCES:
            archive.writestr(ZipInfo(relative), (ROOT / relative).read_bytes(), compress_type=ZIP_DEFLATED)
    versioned = prepare_assets(assets)
    html = (APP / 'index.html').read_text()
    if RUNTIME_MARKER not in html:
        raise ValueError(f'missing {RUNTIME_MARKER!r} marker in index.html')
    (out / 'index.html').write_text(
        html.replace(RUNTIME_MARKER, f'<script src="{versioned}/web.js"></script>', 1)
    )
    return versioned


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True, help='New output directory for the static site.')
    runtime = parser.add_mutually_exclusive_group()
    runtime.add_argument('--pyodide', type=Path, help='Local Pyodide release directory to bundle for offline/LAN use.')
    runtime.add_argument('--pyodide-url', default=DEFAULT_PYODIDE_URL,
                         help=f'Pyodide base URL when not bundling locally (default: {DEFAULT_PYODIDE_URL}).')
    args = parser.parse_args()
    versioned = package_site(args.out, pyodide_dir=args.pyodide, pyodide_url=args.pyodide_url)
    print(f'Staged static Bayesian tree explorer in {args.out} ({versioned})', flush=True)


if __name__ == '__main__':
    main()
