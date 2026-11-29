# Native VOI combat bridge

`voi_combat_bridge` runs the combat simulator and a frozen network. It exposes one decision at a time so a client such as [`DecisionTable`](../../agents/combat/search/voi/table.py) can explore hypothetical moves before committing to a real one. It does not select moves itself or change `nn_play`.

## Build and run

Set up the repository's native inference dependencies, then run:

```sh
cmake -S . -B build/main -DCMAKE_BUILD_TYPE=Release
cmake --build build/main --target voi_combat_bridge
build/main/apps/voi_combat/voi_combat_bridge MODEL_DIR [--gpu] [--trace]
```

`MODEL_DIR` is an exported network directory containing `network.toml`. The bridge defaults to CPU inference. `--gpu` enables the exported TensorRT deployments with CPU fallback; only the CPU backend supplies the optional `thinking` output. `--trace` adds combat views and action labels to roots and action traces (including forced moves) to probes.

## JSON-lines protocol

Send one fight-start object to stdin (the `start` object, not a corpus row wrapping it). The bridge replies with the first non-forced decision, or a fight result if there is none. Each subsequent command gets one reply:

- `{"step":{"node":0,"action":1,"world":0}}` explores a hypothetical action by index in that node's full logits. Slot `0` is the current root; a probe reply supplies the child `slot`, `chance`, `terminal`, `value`, `turn`, and observation `key`. Nonterminal replies also include child logits and action labels. Probes do not advance the real fight.
- `{"play":1}` commits an action by index in the current root's full logits. The reply is the next decision or the fight result (`win`, `capped`, `requests`, and `gpu_requests`). Probe slots reset at each new real decision.

At an unbound node, `world` selects a reproducibly sampled particle. When a probe crosses a chance event, use the same world ID for descendants of that child. A terminal probe reports value `1` for a win and `0` otherwise. `requests` on a probe counts new network evaluations, not cache hits.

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

Each price is the cost of one probe in the selector, and `--cap` is the maximum probes per decision. Without `--scorer`, VOI uses the analytical score. Use `--gpu --jobs 1` with a full TensorRT export if needed. The benchmark refuses to overwrite an existing result journal.

The report gives the fight count, win rate, paired win-rate difference from greedy, and the mean change in actual network requests per fight (cache hits excluded). Win-rate differences are fractions, not percentage points. The 95% percentile bootstrap interval resamples paired starts within each encounter; it assumes starts are independent within an encounter. Capped fights count as non-wins and are reported separately. Use a completed run for comparisons; an interrupted journal may contain only a prefix of the starts.

To compare final-move backups, add `--backup-chance-prior-count K` (for example `7`). At each price this adds a stateless-backup arm paired against the current belief-backed arm, with the same probe policy, price and cap. Pick `K` on calibration starts and lock it before holdout. The report compares stateless directly against belief at the same price. Each VOI arm also compares the estimators on its own identical pre-move DAG snapshots, reporting action disagreements, mean root-value difference (stateless minus belief) and the count of further rolls inside bound particles. Snapshot differences are diagnostics, not accuracy measures. After committed moves diverge, the fights can use different numbers of probes and network requests.
