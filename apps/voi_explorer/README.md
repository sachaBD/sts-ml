# VOI explorer

The duel demo runs without a native binary or checkpoint.

```sh
.venv/bin/python -m apps.voi_explorer.explorer
```

Open <http://127.0.0.1:8006/>. The server defaults to loopback and is intended for local use; it has no authentication.

## Record and replay native combat

Build [`voi_combat_bridge`](../voi_combat/README.md) first. `MODEL_DIR` is an exported network directory and `STARTS` is a fights file ([`environments/combat/starts.py`](../../environments/combat/starts.py)). Set `RECORDINGS` to a new output path.

```sh
PY=.venv/bin/python
BRIDGE=build/main/apps/voi_combat/voi_combat_bridge
$PY -m apps.voi_explorer.record_combat --bridge "$BRIDGE" --model "$MODEL_DIR" \
    --starts "$STARTS" --out "$RECORDINGS" --limit 3
$PY -m apps.voi_explorer.explorer --recordings "$RECORDINGS" \
    --bridge "$BRIDGE" --model "$MODEL_DIR" --starts "$STARTS"
```

With `--recordings` alone, the explorer can display the saved searches. Supply the same bridge, model, and starts used for recording to rerun search at a saved position or advance a live branch by one action or turn. The analytical scorer is the default; the explorer can also load existing scorer JSONs via `--duel-scorer` or `--sts-scorer`, and the recorder via `--scorer`.

## Static browser explorer

Activate Emscripten and build the session with `make voi-wasm`. Obtain the ONNX Runtime Web 1.23.2 `dist`
directory and a Pyodide release directory with its lockfile, Python standard library, and NumPy wheel
(tested with Pyodide 0.29.3). The packaging step copies these assets; no CDN is needed at runtime.
Use CPU ONNX exports with the same encoding and token layout as the WASM build.

```sh
.venv/bin/python -m apps.voi_explorer.package_web \
    --out build/voi-wasm/site --wasm build/voi-wasm --ort "$ORT_WEB_DIST" \
    --pyodide "$PYODIDE_DIR" --starts "$STARTS" --model "$MODEL_DIR"
.venv/bin/python -m apps.voi_explorer.serve_web build/voi-wasm/site
```

Use multiple `--model` arguments to make multiple checkpoints selectable. The output must be a new
directory. Serve its contents over HTTP(S), not `file://`.

On a static host, serve precompressed `.gz` sidecars if supported and cache `assets-*` paths, not the HTML. Keep old asset directories available during a rollout.

## Inspect a decision from Python

Build `voi_combat_bridge` and use a trusted fight start and exported CPU model:

```python
from apps.voi_explorer.api import inspect_decision

report = inspect_decision(start, model=model_directory, moves=[],
                          settings={"budget": 12}, detail="summary")
choice = report["actions"][report["recommended_action"]]
```

`moves` replays an explicit prefix of legal action IDs; the recommended move is never committed.
An action ID is an index within that position's legal actions, not a global card or action ID.
A missing Q or SD is `null` for actions outside the shortlist. Use `detail="full"` for probe frames and graphs. Native and browser inference may differ slightly; the browser does not supply the optional `thinking` output.
