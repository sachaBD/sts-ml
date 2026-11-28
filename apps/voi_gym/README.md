# SearchTree DAG + DecisionTable + CPU RowScorer (`voi_gym`)

```sh
PY=/home/sborowsk/project/sts/combat_rl/.venv/bin/python
$PY -m apps.voi_gym.train_scorer --mode duel --out runs/duel-row-scorer.json
$PY -m apps.voi_gym --seeds 128 --budget 12 --prices .003 .001 .0005 --scorer runs/duel-row-scorer.json
$PY -m apps.voi_gym.explorer --host 0.0.0.0 --port 8006 --duel-scorer runs/duel-row-scorer.json
$PY -m unittest agents.combat.search.voi_gym.test_voi_gym apps.voi_gym.test_session apps.voi_gym.test_train_scorer apps.voi_gym.test_explorer apps.voi_gym.test_live_combat apps.voi_combat.test_benchmark
```

The toy `Duel` gym and native Slay the Spire combat share three focused modules under `agents/combat/search/voi_gym/`:

- **`tree.py` (`SearchTree` DAG):** Stores full un-renormalized `π_full`, `excluded_mass`, `value v`, signed `thinking[8,24,64,160]`, `innovation`, and `spent` at every evaluated node. Deterministic vs. stochastic transitions are governed strictly by `edge.chance`; `Chance` edges shrink `n` sampled particles toward the edge prior via `chance_outcomes` (`(c − n)/c` prior + `1/c` per sampled world, `c = 8`); upper envelopes memoize per DAG node ID.
- **`table.py` (`Belief` & `DecisionTable`):** Uses one stationary immediate prior SD (`s₀ · max(0.25, 2√(v(1−v)))`, terminals exact `0`) with bounded depth variance (`spawn_bounded_child`), recomputing frontier rows from scratch after every evaluation.
- **`scorer.py` (`RowScorer`):** Scores every unit-cost frontier step against `Score(STOP) == 0` via standardized Ridge residuals trained on telescopic counterfactual forks:
  $$\text{Score}(e \mid T, B, \lambda) = (\text{VOI}_1(e) - \lambda) + r_{\text{imm}}(\phi_{\text{imm}}(e, T)) + \mathbf{1}[B > 1]\, r_{\text{cont}}(\phi_{\text{cont}}(e, T, B, \lambda))$$
  When unweighted (`DEFAULT_SCORER`), $r_{\text{imm}} = r_{\text{cont}} = 0$, reducing cleanly to analytical `VOI₁ − λ`.

## What the fitters grade

Both fitters force one candidate evaluation from the same snapshot. The immediate label grades
its selected root move against STOP. For the continuation label, a fixed immediate-only scorer
can buy **any** frontier row (including rivals) or STOP, for at most `B − 1` further unit-cost
evals. The label is the change in selected-move grade after that continuation, minus the cost
of every extra eval. The first eval's price is already in `VOI₁ − λ`.

Duel labels and validation enumerate intents and shocks to score the chosen opener, with the
same public greedy-Q response policy after every opener. The fork cannot change that policy.
The reported oracle is the best opener under that same response policy, not an optimal
contingent plan.

## Native STS counterfactual fitting, recordings & live replay

Native fitting uses a **one-step successor-value proxy**, not fight win-rate ground truth.
Each root move is applied with forced actions to its next decision or terminal state. The
label uses the successor NN value (or terminal result), averaged across shared held-out
particle IDs 8–11 for chance transitions; a deterministic transition is evaluated once.
This is a small particle sample and inherits NN bias; it does not test the later policy or
measure paired fight wins. Compare policies with a separate equal-budget fight benchmark
before claiming a win-rate improvement. Refit any scorer trained with older label semantics.

```sh
$PY -m apps.voi_gym.train_scorer --mode sts --bridge build/main/apps/voi_combat/voi_combat_bridge \
  --model "$MODEL_DIR" --starts "$STARTS_JSONL" --out runs/sts-row-scorer.json --limit 3
$PY -m apps.voi_gym.record_combat --bridge build/main/apps/voi_combat/voi_combat_bridge \
  --model "$MODEL_DIR" --starts "$STARTS_JSONL" --scorer runs/sts-row-scorer.json \
  --out runs/native-fights-state.jsonl --limit 3 --overwrite
$PY -m apps.voi_gym.explorer --host 0.0.0.0 --port 8006 \
  --duel-scorer runs/duel-row-scorer.json --sts-scorer runs/sts-row-scorer.json \
  --recordings runs/native-fights-state.jsonl --starts "$STARTS_JSONL" \
  --bridge build/main/apps/voi_combat/voi_combat_bridge --model "$MODEL_DIR"
```
