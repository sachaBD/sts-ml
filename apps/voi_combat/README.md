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

## Batched GPU benchmark

Build `voi_batch_bridge` and use the full TensorRT export. The runner plays one
operating point, batching independent fights on one network. Omit `--price` for
a same-runner greedy reference. `--workers` sets the number of Python search
processes; `--slots` is the number of live fights per process.

```sh
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m apps.voi_combat.batched \
    --bridge build/main/apps/voi_combat/voi_batch_bridge --model "$MODEL_DIR" \
    --starts "$STARTS_JSONL" --out runs/voi-batched/fights.jsonl \
    --price .006 --observation-model "$FITTED_MODEL" --workers 8 --slots 16
```

Use the final `fights_per_second` for whole-run throughput, not the mean elapsed
fight time (fights overlap). The bridge prints a batch-size histogram by backend
to stderr. Use `apps.voi_combat.report` to compare against a saved reference.

## Quick benchmark: one operating point per run

Use the fixed 144-fight development panel at `runs/benchmark/unified-filter/starts.jsonl` if available.
Set `MODEL_DIR` to the full TensorRT export, and set `BRIDGE` and `STARTS_JSONL` to the executable and panel
(or use absolute paths to the shared artifacts from a worktree). Run the baselines once, then run each
candidate separately with the same starts, checkpoint, backend, and cap:

```sh
PY=.venv/bin/python
OUT=runs/voi-quick
$PY -m apps.voi_combat.benchmark --bridge "$BRIDGE" --model "$MODEL_DIR" --starts "$STARTS_JSONL" \
    --gpu --greedy --out "$OUT/greedy.jsonl"
$PY -m apps.voi_combat.benchmark --bridge "$BRIDGE" --model "$MODEL_DIR" --starts "$STARTS_JSONL" \
    --gpu --price .002 --cap 128 --shortlist 5 --out "$OUT/voi-baseline.jsonl"
$PY -m apps.voi_combat.benchmark --bridge "$BRIDGE" --model "$MODEL_DIR" --starts "$STARTS_JSONL" \
    --gpu --price .004 --cap 128 --shortlist 5 --out "$OUT/price-004.jsonl"
$PY -m apps.voi_combat.report "$OUT/price-004.jsonl" --reference "$OUT/voi-baseline.jsonl"
```

Compare paired win deltas and network requests per fight. GPU requests show how much work actually
reached TensorRT; compare elapsed time only under similar machine load. New bridge journals retain
non-forced decision counts for each combat turn, and the report pools them into a histogram. The
report pairs by fight ID and rejects mismatched panels. Keep the start contents fixed as well as the IDs. Use the same commands
with fresh, deck-disjoint starts and locked settings for the slow benchmark.

## Paired-fight benchmark

Compare VOI against the **greedy network policy** (highest logit, no probes), not against `nn_play` or Gumbel search. Each arm plays every input start through victory, defeat, or the bridge's fight cap. Starts are JSONL rows with `fight_id` and `start` fields; use held-out starts for evaluation.

```sh
PY=.venv/bin/python
OUT=runs/voi-benchmark/fights.jsonl
$PY -m apps.voi_combat.benchmark --bridge build/main/apps/voi_combat/voi_combat_bridge \
    --model "$MODEL_DIR" --starts "$STARTS_JSONL" --out "$OUT" \
    --prices .002 .0005 --cap 128 --shortlist 5 --jobs 4
$PY -m apps.voi_combat.report "$OUT"
```

Prices are win-probability fractions (`.002` = 0.2 percentage points per probe). Use `--compare-legacy` for a paired comparison with the previous selector, or `--legacy-selector` to run it instead. Use `--gpu --jobs 1` with a full TensorRT export if needed.

The report gives the fight count, win rate, paired win-rate difference from greedy, and the mean change in actual network requests per fight (cache hits excluded). Win-rate differences are fractions, not percentage points. The 95% percentile bootstrap interval resamples paired starts within each encounter; it assumes starts are independent within an encounter. Capped fights count as non-wins and are reported separately. Use a completed run for comparisons; an interrupted journal may contain only a prefix of the starts.

### Calibration inputs

Run `.venv/bin/python -m apps.voi_combat.collect_probes` with the same `--bridge`, `--model`, `--starts`, and `--out` arguments. Split by fight or deck before fitting. Shared world IDs are intentional; these are NN observations, **not** independent continuation grades.
