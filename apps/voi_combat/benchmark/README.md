# VOI benchmarks

Build `voi_batch_bridge` and use a full TensorRT export. Run each price separately
on the same fights file ([`environments/combat/starts.py`](../../../environments/combat/starts.py)). Omit `--price`
for a greedy reference and omit `--observation-model` for the default estimator.

```sh
PY=.venv/bin/python
OPENBLAS_NUM_THREADS=1 $PY -m apps.voi_combat.benchmark.batched \
    --bridge build/main/apps/voi_combat/voi_batch_bridge --model "$MODEL_DIR" \
    --starts "$STARTS" --out runs/voi-batched/price-006.jsonl \
    --price .006 --observation-model "$FITTED_MODEL"
$PY -m apps.voi_combat.benchmark.report runs/voi-batched/price-006.jsonl \
    --reference runs/voi-batched/greedy.jsonl
```

Use `fights_per_second` for throughput; elapsed fight times overlap. A saved
reference should use the same starts, simulator, and checkpoint. Use fresh,
deck-disjoint starts to confirm settings selected in a price sweep. Capped
fights count as losses.

For single-fight debugging or legacy-selector comparisons, use
`python -m apps.voi_combat.benchmark.serial --help` with `voi_combat_bridge`.
