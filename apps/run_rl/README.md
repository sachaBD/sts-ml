# Full-run collector

Build the native collector with `cmake --build build/main --target run_play` after setting up the project's ONNX Runtime and CUDA toolkit dependencies. The collector reads one JSON job per line from standard input and writes one JSON result per job. Each job takes a Neow `seed` or a reconstructed Mega Crit `position`. Results include the input `index` because jobs can finish out of order.

```sh
printf '%s\n' '{"seed":17}' '{"seed":27}' |
  build/main/apps/run_rl/run_play --cpu --combat path/to/combat-export --heuristic --telemetry run.jsonl
```

The combat export is a model directory with a `network.toml` manifest. Combat always uses greedy action selection. Pass a macro export directory with `--macro` to use its policy in place of the heuristic. Use `--deck-tokens` with a macro export trained with deck tokens. `--sample-macro` samples macro actions with the job's `policy_seed`. `--record-strategy` includes macro observations, actions, behavior log probabilities, values, and a replayable action prefix. Pass `--cpu` for CPU-compatible FP32 ONNX exports with no fixed GPU deployments.

## Macro expert iteration

```sh
.venv/bin/python -m apps.run_rl.expert_iteration \
  --checkpoint runs/full-run-ppo-act-clears-balanced/best.pt \
  --out runs/macro-gumbel --seed 29800000 --episodes 32 --budget 16 --device cuda
```

Use a full-run act-clear checkpoint. The driver preserves its macro token format, reward weights, and Act 3 or full-run horizon. Each round exports the current macro policy, collects new Ironclad A20 runs from Neow, then trains the actor on the legal-action search targets and the scalar critic on discounted realized returns. The combat network is exported once; both real and imagined fights use the same greedy combat policy. Collection uses batched CPU inference; `--device` controls only training. Each round saves its trajectories, telemetry, and `trained.pt` under the output directory.

`run_play --search-budget N` also enables search independently of training. Supply a separate `search_seed` with each job. `--search-noise 1` enables root exploration; the default is zero. Search spends the budget at the root, evaluating each sampled action at the next macro choice or terminal state. It resamples unrevealed outcomes without using the run seed, keeps revealed offers and the current map fixed, and conditions encounter draws on the consumed queue. This is a public-history approximation, not a posterior over LightSpeed seeds: in particular, relic pools exclude publicly revealed relics rather than reconstructing silently discarded draws. Search targets use completed Q and never include the sampled Gumbels themselves.
## Trajectory value labels

Results distinguish `death`, `capped`, `act3_clear` (finished without entering Act 4), and `heart_win` in `outcome`. With `--record-strategy`, `floor_ends` also records HP before a macro action leaves a floor and at actual termination. When a boss fight advances the floor inline, the recorded HP is the final in-combat HP, before post-combat and next-room effects. Death records zero HP; a cap does not label the unfinished floor. `act3_clear_floor` marks the floor where the second Act 3 boss was defeated, even when collection continues into Act 4.

`apps.run_rl.targets.value_targets` turns these records into direct value labels for the Act 3 or Heart objective. Success has its own class; caps mask the outcome unless the objective was already reached. HP labels use absolute floors and mask unobserved boundaries. The current floor is separate from the strictly future floors.

Pass `--outcome-heads` to train the new value heads alongside the scalar critic. A scalar-only warm start uses scalar search for its first round; on later rounds (or when resuming a checkpoint with trained heads), search backs up the predicted absolute utility rather than discounted incremental rewards. The default utility is normalized expected floor progress plus a small end-of-current-floor HP bonus. Increase `--success-weight` toward `1` to favor success probability. If running a round's ONNX `teacher` export directly with `run_play`, use `--outcome-success-weight` with the same weight and match the objective (`--act3-goal` or full game). An export from a scalar warm-up round does not use that flag.

`--soft-policy` independently enables the training-only fourth-root policy loss. Neither auxiliary policy logits nor additional value readouts change the native inference interface.
