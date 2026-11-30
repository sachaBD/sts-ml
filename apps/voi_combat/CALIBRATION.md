# Fit the VOI observation model

Use a frozen export and an independent calibration panel of fight starts. Keep the
full-fight benchmark decks out of calibration. `BRIDGE` is a newly built
`voi_combat_bridge` and `MODEL` is the full export when using `--gpu`.

```sh
PY=.venv/bin/python
$PY -m apps.voi_combat.calibrate collect --bridge "$BRIDGE" --model "$MODEL" \
    --gpu --starts "$CALIBRATION_STARTS" --out runs/voi-calibration/greedy.jsonl
$PY -m apps.voi_combat.calibrate collect --bridge "$BRIDGE" --model "$MODEL" \
    --gpu --starts "$OTHER_CALIBRATION_STARTS" --price .002 --seed 1 \
    --out runs/voi-calibration/voi.jsonl
$PY -m apps.voi_combat.calibrate fit runs/voi-calibration/{greedy,voi}.jsonl \
    --out runs/voi-calibration/model.json
```

The `fit` output is a `--observation-model` override for `apps.voi_combat.benchmark`.
It uses a fitted **constant** `fixed_action_sd` instead of the default per-node
regret calibration. The default selector is unchanged when that field is omitted.

`collect` samples every `--stride` decisions with a random phase per fight. It
forces each shortlisted move, probes once on deterministic edges and samples
`--worlds` independent particles per stochastic edge. For each resulting public
state it records the NN value and two groups of `--rollouts` greedy continuations.
The bridge samples fresh hidden worlds from that resulting observation for each
continuation; it does not commit any probes or grades to the live fight. Terminals
are graded exactly; caps are non-wins. Grades measure the frozen greedy policy's
continuation win probability, not optimal play or exact values of hidden worlds.

The fit uses within-node action differences for the logit slope, and sibling error
cross-products for shared variance. It subtracts shared variance and finite-world
sampling variance from action residual variance. Independent rollout groups let it
estimate these moments without counting rollout noise as model noise. Variation
across worlds of the same action estimates world variance; same-world NN error
estimates network error (RMSE, including bias). The slope is fit before clipping;
residuals are measured against the clipped anchors used by the controller. These are
pooled moments, not per-encounter or per-value calibrations.

Start with a small pilot (`--limit`, `--worlds 2`, `--rollouts 2`). The fitter prints
sample counts, mean anchor error and raw variance estimates; a nonpositive variance
is floored to SD `.0001` for serialization, not evidence of zero uncertainty.
Repeat the fit on a separate deck-disjoint calibration panel to check stability;
if the moments disagree or hit the floor, collect more data before trusting the
fit. Then run the paired full-fight benchmark on untouched decks to measure wins
at comparable compute. Do not choose a model on its own calibration grades alone.

## Batched replay pilot

The faster path samples one multi-action state per replay deck, with equal quotas
per boss. It uses Gumbel continuation values instead of completed fight outcomes.
Those values share the same evaluator, so the independent world draws estimate
sampling noise, not shared search or evaluator bias. Do not interpret the fitted
`nn_sd` as error against ground truth.

Use a completed state-format replay shard and a grader built with the **same
simulator and codec as the shard**. Matching the codec integer alone does not
prove compatibility. Build `voi_replay_grade` in that checkout; its model must
also match the checkout's input encoding. Set the same CUDA/TensorRT loader path
as for `nn_play` (see `agents.combat.player.play.gpu_environment`).

```sh
$PY -m apps.voi_combat.replay_calibrate sample "$SHARD" "$PILOT"
"$GRADER" "$MODEL" "$PILOT/states.bin" < "$PILOT/jobs.jsonl" > "$PILOT/grades.jsonl"
$PY -m apps.voi_combat.replay_calibrate summarize "$PILOT" > "$PILOT/report.json"
```

By default the sampler selects 100 decks per boss and reserves 20% of the decks
for an independent fit. Each job grades the four top moves (or all if fewer),
using one forced outcome for a deterministic edge or four for a chance edge.
Nonterminal continuations get two independent searches of 64 simulations each.
Ten of the same states per boss repeat the forced outcomes at 256 simulations.
The report compares graded action gaps and top moves across budgets, variability
between draws, and parameters across splits. Search simulations are a ceiling on
expansions, not equivalent to inference requests; the grader counts requests
separately and reports which backend served them.
