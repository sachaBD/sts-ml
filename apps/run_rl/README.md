# Full-run collector

Build the native collector with `cmake --build build/main --target run_play` after setting up the project's ONNX Runtime and CUDA toolkit dependencies. The collector reads one JSON job per line from standard input and writes one JSON result per job. Each job takes a Neow `seed` or a reconstructed Mega Crit `position`. Results include the input `index` because jobs can finish out of order.

```sh
printf '%s\n' '{"seed":17}' '{"seed":27}' |
  build/main/apps/run_rl/run_play --cpu --combat path/to/combat-export --heuristic --telemetry run.jsonl
```

The combat export is a model directory with a `network.toml` manifest. Combat always uses greedy action selection. Pass a macro export directory with `--macro` to use its policy in place of the heuristic. Use `--deck-tokens` with a macro export trained with deck tokens. `--sample-macro` samples macro actions with the job's `policy_seed`. `--record-strategy` includes macro observations, actions, behavior log probabilities, values, and a replayable action prefix. Pass `--cpu` for CPU-compatible FP32 ONNX exports with no fixed GPU deployments, or `--cuda` to serve the same exports from ONNX Runtime CUDA sessions. Under `--cuda` the combat and macro sessions each get half of the device's free memory, less headroom, as one fixed arena; each runs only as many lanes as its largest batch fits in that arena, and prints the fit at startup.

## Macro expert iteration

```sh
.venv/bin/python -m apps.run_rl.expert_iteration \
  --checkpoint runs/full-run-ppo-act-clears-balanced/best.pt \
  --out runs/macro-gumbel --seed 29800000 --device cuda
```

Use a full-run act-clear checkpoint. The driver preserves its macro token format, reward weights, and Act 3 or full-run horizon. Each round exports the current macro policy, collects new Ironclad A20 runs from Neow, then trains the actor on the legal-action search targets and the scalar critic on discounted realized returns from full-search positions. Self-play randomly mixes full searches with root Gumbel noise and cheaper noise-free fast searches; both play the move search selects, and only full searches become training rows. The combat network is exported once and both real and imagined fights use its greedy policy. With a CUDA `--device`, collection runs on the GPU, batching macro and combat evaluations from every active run, played and searched; otherwise it uses the CPU. Each round saves its trajectories, telemetry, and `trained.pt` under the output directory and prints throughput, batch fill, and inference counts.

`run_play --search-budget N` also enables search independently of training. Supply a separate `search_seed` with each job. `--search-noise 1` enables root exploration on full searches; the default is zero. Passing `--search-fast-budget M --search-full-share P` enables playout cap randomization: each non-forced macro move runs a full search (budget `N`, configured root noise) with probability `P` and a fast noise-free search (budget `M`) otherwise. `--record-strategy` records only full searches when searching, with each row's `return` discounted over every macro step of the run. Search spends the budget at the root, evaluating each sampled action at the next macro choice or terminal state. It resamples unrevealed outcomes without using the run seed, keeps revealed offers and the current map fixed, and conditions encounter draws on the consumed queue. This is a public-history approximation, not a posterior over LightSpeed seeds: in particular, relic pools exclude publicly revealed relics rather than reconstructing silently discarded draws. Search targets use completed Q and never include the sampled Gumbels themselves.

`--outcome-heads` trains on observed run outcomes and floor-end HP. A scalar warm start uses scalar search for round one; later rounds use floor progress plus HP, or favor success with `--success-weight` closer to `1`. When using the exported teacher directly, match its weight with `run_play --outcome-success-weight` and use the same objective. `--soft-policy` independently enables the training-only softened search target.

With `--record-strategy`, `floor_ends` records HP when leaving a floor (final combat HP for inline boss transitions). Death is zero HP; simulator caps leave the unfinished floor unlabeled. `act3_clear_floor` marks the Act 3 objective even if collection continues into Act 4.
