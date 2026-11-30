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

## Paired-fight benchmark

Compare VOI against the **greedy network policy** (highest logit, no probes), not against `nn_play` or Gumbel search. Each arm plays every input start through victory, defeat, or the bridge's fight cap. Starts are JSONL rows with `fight_id` and `start` fields; use held-out starts for evaluation.

```sh
PY=.venv/bin/python
OUT=runs/voi-benchmark/fights.jsonl
$PY -m apps.voi_combat.benchmark --bridge build/main/apps/voi_combat/voi_combat_bridge \
    --model "$MODEL_DIR" --starts "$STARTS_JSONL" --out "$OUT" \
    --prices .002 .0005 --cap 12 --jobs 4
$PY -m apps.voi_combat.report "$OUT"
```

Prices are win-probability fractions (`.002` = 0.2 percentage points per probe). Use `--compare-legacy` for a paired comparison with the previous selector, or `--legacy-selector` to run it instead. Use `--gpu --jobs 1` with a full TensorRT export if needed.

The report gives the fight count, win rate, paired win-rate difference from greedy, and the mean change in actual network requests per fight (cache hits excluded). Win-rate differences are fractions, not percentage points. The 95% percentile bootstrap interval resamples paired starts within each encounter; it assumes starts are independent within an encounter. Capped fights count as non-wins and are reported separately. Use a completed run for comparisons; an interrupted journal may contain only a prefix of the starts.

### Calibration inputs

Run `.venv/bin/python -m apps.voi_combat.collect_probes` with the same `--bridge`, `--model`, `--starts`, and `--out` arguments. Split by fight or deck before fitting. Shared world IDs are intentional; these are NN observations, **not** independent continuation grades.
