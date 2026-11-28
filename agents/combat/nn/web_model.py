"""Describe a combat CPU export for ONNX Runtime Web, without copying or repacking weights."""
import argparse
import json
from pathlib import Path
import tomllib

import onnx


def web_manifest(directory: Path) -> dict:
    spec = tomllib.loads((directory / 'network.toml').read_text())
    graph = Path(spec['cpu']['file'])
    model = onnx.load(directory / graph, load_external_data=False)
    external = sorted({entry.value for tensor in model.graph.initializer
                       for entry in tensor.external_data if entry.key == 'location'})
    for location in external:
        if not (directory / graph.parent / location).is_file():
            raise FileNotFoundError(location)
    return dict(encoding=spec['encoding'], onnx=graph.as_posix(), external=external)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    print(json.dumps(web_manifest(args.directory), indent=2))


if __name__ == '__main__':
    main()
