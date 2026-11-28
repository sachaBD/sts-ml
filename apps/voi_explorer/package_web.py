"""Stage a static browser VOI explorer from local builds and exported combat models."""
import argparse
import gzip
from hashlib import file_digest, sha256
from itertools import islice
import json
from pathlib import Path
from shutil import copy2, copytree
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from sts_lightspeed.enums import CARDS

from agents.combat.nn.web_model import web_manifest

ROOT = Path(__file__).resolve().parents[2]
EXPLORER = Path(__file__).resolve().parent


def write_json(path, value):
    path.write_text(json.dumps(value))


def prepare_assets(directory):
    digest = sha256()
    for path in sorted(p for p in directory.rglob('*') if p.is_file()):
        with path.open('rb') as source:
            digest.update(path.relative_to(directory).as_posix().encode() + b'\0')
            digest.update(file_digest(source, 'sha256').digest())
        if path.suffix in {'.wasm', '.onnx', '.data', '.js', '.mjs', '.json'} and path.stat().st_size >= 1024:
            data = path.read_bytes()
            packed = gzip.compress(data, compresslevel=6, mtime=0)
            if len(packed) < 0.95 * len(data):
                path.with_name(path.name + '.gz').write_bytes(packed)
    versioned = directory.with_name('assets-' + digest.hexdigest()[:24])
    directory.rename(versioned)
    return versioned.name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('out', 'wasm', 'ort', 'pyodide', 'starts'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--model', type=Path, action='append', required=True)
    parser.add_argument('--limit', type=int, default=12)
    args = parser.parse_args()
    with args.starts.open() as rows:
        starts = [json.loads(line) for line in islice(rows, args.limit)]
    if not starts:
        parser.error('provide at least one fight start')
    args.out.mkdir(parents=True, exist_ok=False)
    out = args.out / "assets"
    out.mkdir()
    for file in ('voi.js', 'voi.wasm'):
        copy2(args.wasm / file, out)
    for file in ('web.js', 'web_worker.js'):
        copy2(EXPLORER / file, out)
    runtime = out / 'runtime'
    runtime.mkdir()
    copy2(ROOT / 'infra/inference/web/runtime.js', runtime)
    for file in ('ort.wasm.min.js', 'ort-wasm-simd-threaded.mjs', 'ort-wasm-simd-threaded.wasm'):
        copy2(args.ort / file, runtime)
    copy2(ROOT / 'apps/combat_inspector/wasm/THIRD_PARTY_NOTICES.txt', runtime)
    copytree(args.pyodide, out / 'pyodide')
    models = []
    for i, source in enumerate(args.model):
        manifest = web_manifest(source)
        target = out / 'models' / str(i)
        target.mkdir(parents=True)
        graph = Path(manifest['onnx'])
        for file in (graph, *(graph.parent / name for name in manifest['external'])):
            (target / file).parent.mkdir(parents=True, exist_ok=True)
            copy2(source / file, target / file)
        write_json(target / 'model.json', manifest)
        models.append(dict(url=f'./models/{i}/model.json', name=f'{source.name} ({manifest["encoding"]})'))
    write_json(out / 'site.json', dict(models=models, cards=CARDS,
        fights=[dict(name=row['fight_id'], start_json=json.dumps(row['start'])) for row in starts]))
    with ZipFile(out / 'search.zip', 'w', ZIP_DEFLATED) as archive:
        for directory, files in (
            ('agents/combat/search/voi', ('table.py', 'scorer.py', 'tree.py')),
            ('apps/voi_combat', ('client.py',)),
            ('apps/voi_explorer', ('decision.py', 'decision_view.py', 'live_combat.py', 'record_combat.py', 'web_search.py')),
        ):
            for file in files:
                name = f'{directory}/{file}'
                archive.writestr(ZipInfo(name), (ROOT / name).read_bytes(), compress_type=ZIP_DEFLATED)
    versioned = prepare_assets(out)
    html = (EXPLORER / 'explorer.html').read_text()
    (args.out / 'index.html').write_text(html.replace('<!-- browser runtime -->',
        f'<script src="{versioned}/web.js"></script>'))


if __name__ == '__main__':
    main()
