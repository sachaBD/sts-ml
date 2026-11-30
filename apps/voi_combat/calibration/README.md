# Fit VOI from replay

Use a completed state replay shard and a `voi_replay_grade` build from the same
simulator and codec as the shard. The model export must match the build's encoding.
Use the same CUDA/TensorRT loader path as for `nn_play`.

```sh
PY=.venv/bin/python
$PY -m apps.voi_combat.calibration.replay_calibrate sample "$SHARD" "$PANEL"
"$GRADER" "$MODEL" "$PANEL/states.bin" < "$PANEL/jobs.jsonl" > "$PANEL/grades.jsonl"
$PY -m apps.voi_combat.calibration.replay_calibrate fit "$PANEL" "$PANEL/model.json"
```

Repeat `fit` with `--split check` and a new output path to compare estimates on
other decks. A nonpositive raw variance is floored for serialization, not
proof of zero uncertainty. The grades are search estimates that share an
evaluator, not independent evidence of true win probability.

Pass the fitted JSON as `--observation-model` to the benchmark. This opts into a
constant action SD; it does not replace the default regret curve. Compare wins
and compute on untouched full fights before adopting the fit.
