# Native VOI combat bridge

`voi_combat_bridge` runs the combat simulator and a frozen network. It exposes one decision at a time so the [benchmark](benchmark.py) can explore hypothetical moves before committing to a real one. It does not select moves itself or change `nn_play`.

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

Each price is the cost of one probe as a win-probability fraction (`.002` = 0.2 percentage points). `--cap` is the maximum probes per decision. The default one-eval selector builds a [decision table](../../agents/combat/search/voi/decision_table.py) from the observed DAG. The play row scores λ, and each probe row scores its expected win-rate improvement over playing now. The highest score wins; ties favor play. It starts with an empty search for each real move. The correlated forecast uses the same uncertainty model as the backup. Its default parameters are uncalibrated and do not use the thinking curve. The bridge only reports chance after the first probe, so before then the forecast uses a deterministic/chance mixture. For the previous belief-based selector use `--legacy-selector`; `--scorer` and `--adaptive-scale` also select that path. Use `--gpu --jobs 1` with a full TensorRT export if needed. The benchmark refuses to overwrite an existing result journal.

The report gives the fight count, win rate, paired win-rate difference from greedy, and the mean change in actual network requests per fight (cache hits excluded). Win-rate differences are fractions, not percentage points. The 95% percentile bootstrap interval resamples paired starts within each encounter; it assumes starts are independent within an encounter. Capped fights count as non-wins and are reported separately. Use a completed run for comparisons; an interrupted journal may contain only a prefix of the starts.

### Forecast parameters and calibration inputs

Use `--compare-legacy` to add the previous belief-based selector as a paired benchmark reference. `--observation-model parameters.json` overrides parameters of the single stateless controller; supported fields are `prior_scale`, `shared_sd`, `nn_sd`, `world_sd`, `unknown_chance_probability`, and `thinking_weights` (one coefficient per curve slot, on log predictive SD; empty disables it), plus `log_regret_scale` and `regret_power`, which set each node's action SD (see `ObservationModel` in `agents/combat/search/voi/estimation.py`). A deterministic NN result is still an imperfect value estimate; a sampled terminal outcome is exact only for the observed world. The bridge does not classify first-probe chance in advance, so this arm prices a configurable deterministic/chance mixture at unbound unresolved edges. The forecast currently uses value-only synthetic observations (not a model of terminal flags, transpositions, or new policy logits).

For calibration inputs, run `python -m apps.voi_combat.collect_probes` with the same `--bridge`, `--model`, `--starts`, and `--out` arguments. It logs paired initial siblings and repeated stochastic worlds on the greedy path, without selecting probes by the VOI threshold. Shared world IDs are intentional. Split by fight or deck before fitting; these are NN observations, **not** independent continuation grades. The fitting procedure, ThinkingHead ablation on exports that supply it, and offline continuation comparison remain separate experiments (#275).
