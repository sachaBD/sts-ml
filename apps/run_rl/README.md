# Full-run collector

Build the native collector with `cmake --build build/main --target run_play` after setting up the project's ONNX Runtime and CUDA toolkit dependencies. The collector reads one JSON job per line from standard input and writes one JSON result per job. Each job takes a Neow `seed` or a reconstructed Mega Crit `position`. Results include the input `index` because jobs can finish out of order.

```sh
printf '%s\n' '{"seed":17}' '{"seed":27}' |
  build/main/apps/run_rl/run_play --cpu --combat path/to/combat-export --heuristic --telemetry run.jsonl
```

The combat export is a model directory with a `network.toml` manifest. Combat always uses greedy action selection. Pass a macro export directory with `--macro` to use its policy in place of the heuristic. Use `--deck-tokens` with a macro export trained with deck tokens. `--sample-macro` samples macro actions with the job's `policy_seed`. `--record-strategy` includes macro observations, actions, behavior log probabilities, values, and a replayable action prefix. Pass `--cpu` for CPU-compatible FP32 ONNX exports with no fixed GPU deployments.
