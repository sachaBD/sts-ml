# VOI explorer

Inspect a value-of-information search one probe at a time: compare the frontier scores, see how an observation changes the root estimates, and inspect the search DAG. The duel demo runs without a native binary or checkpoint.

```sh
.venv/bin/python -m apps.voi_explorer.explorer
```

Open <http://127.0.0.1:8006/>. The server defaults to loopback and is intended for local use; it has no authentication.

## Record and replay native combat

Build [`voi_combat_bridge`](../voi_combat/README.md) first. `MODEL_DIR` is an exported network directory and `STARTS_JSONL` contains rows with `fight_id` and `start` fields. Set `RECORDINGS` to a new output path.

```sh
PY=.venv/bin/python
BRIDGE=build/main/apps/voi_combat/voi_combat_bridge
$PY -m apps.voi_explorer.record_combat --bridge "$BRIDGE" --model "$MODEL_DIR" \
    --starts "$STARTS_JSONL" --out "$RECORDINGS" --limit 3
$PY -m apps.voi_explorer.explorer --recordings "$RECORDINGS" \
    --bridge "$BRIDGE" --model "$MODEL_DIR" --starts "$STARTS_JSONL"
```

With `--recordings` alone, the explorer can display the saved searches. Supply the same bridge, model, and starts used for recording to rerun search at a saved position or advance a live branch by one action or turn. The analytical scorer is the default; the explorer can also load existing scorer JSONs via `--duel-scorer` or `--sts-scorer`, and the recorder via `--scorer`.
