# Combat regret benchmark

Sample one multi-action decision per fight along the greedy policy. At that position, run two deep Gumbel searches on independent world draws and save their action values. This estimates **how much better a searched move looked than the prior move**; it does not measure the payoff of a particular extra probe or replace a full-fight benchmark. Ranking by draw A and scoring against draw B helps show how much of the measured regret is reproducible. Per-action values are search estimates, not ground truth; the legacy metric uses the minimum visited value when the prior was unvisited.

Use held-out starts with distinct fight IDs and preferably distinct decks. Input files use the usual JSONL `fight_id` and `start` fields. Example smoke run from the repository root:

```sh
cmake --build build/main --target thinking_eval_collect _encoding_bridge
.venv/bin/python -m apps.thinking_eval.eval run \
  --collect-model "$EXPORT" --fights "$STARTS" --per-file 3 \
  --sims 32 --particles 2 --actors 2 --slots 4 --cpu \
  --out runs/regret-smoke
```

Drop the smoke overrides for a deep reference. The output directory contains `positions.jsonl` (two draws, action estimates and metadata), `states.bin` (packed state and legal action order), and the report. Optionally pass `--eval-model NAME=EXPORTED_MODEL_DIR` to score an exported ThinkingHead model on the same positions. The model directory must expose `thinking` in its CPU ONNX export; the analyzer uses the export, not its training checkpoint.

To read an archived run without decoding states, including any recorded Horizon grades:

```sh
.venv/bin/python -m apps.thinking_eval.eval analyze --dir "$ARCHIVE"
```

Add `--report-dir` to write a new report. The analyzer does not overwrite saved artifacts. Add `--eval-model` only for states collected with a matching codec and simulator build. The existing val1500 archive uses codec v5 while current `main` uses v6: its labels and grades are readable, but scoring a new model on its packed states requires the original build. Fresh collection does not require Horizon.

For analysis, `apps.thinking_eval.dataset` flattens an archive into one row per position (labels, Horizon grades, and a materialized model's value/policy/ThinkingHead outputs); see its module docstring and `COLUMNS`. The val1500 archive has `features/iter003.parquet` and `features/iter004.parquet`.
`python -m apps.thinking_eval.fit_regret NAME` fits the VOI selector's expected-regret constants (`log_regret_scale`, `regret_power` in `agents/combat/search/voi/estimation.py`) from a materialized model and prints the cross-validated feature comparison.
