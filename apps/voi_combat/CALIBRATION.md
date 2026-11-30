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
