# Native VOI combat bridge

## Build and run

Set up the repository's native inference dependencies, then run:

```sh
cmake -S . -B build/main -DCMAKE_BUILD_TYPE=Release
cmake --build build/main --target voi_combat_bridge
build/main/apps/voi_combat/voi_combat_bridge MODEL_DIR [--gpu] [--trace]
```

`MODEL_DIR` is an exported network directory containing `network.toml`. The bridge defaults to CPU inference. `--gpu` enables the exported TensorRT deployments with CPU fallback; only the CPU backend supplies the optional `thinking` output. `--trace` adds combat views and action labels to roots and action traces (including forced moves) to probes.

## JSON-lines protocol

Send the fight's `start` object, not the wrapping corpus row. Then send `{"step":{"node":0,"action":1,"world":0}}` to probe or `{"play":1}` to commit. Action indices refer to the full logits. Slot `0` is the current root; slots reset after a play. Below a chance transition, reuse the world ID that produced the child.

## Benchmarks

See [VOI benchmarks](benchmark/README.md) for GPU evaluation and price sweeps.

## Calibration inputs

Run `.venv/bin/python -m apps.voi_combat.collect_probes` with the same `--bridge`, `--model`, `--starts`, and `--out` arguments. Split by fight or deck before fitting. Shared world IDs are intentional; these are NN observations, **not** independent continuation grades.
