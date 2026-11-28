# Combat inspector

Inspect why a combat agent chose an action by replaying a fight, running scheduled Gumbel searches, and steering
simulations on the same search graph. Inspection reruns search; it does not retrieve training-time searches.

All backends share one C++ engine (`inspection.hpp` / `inspection.cpp`) and public board representation
(`environments/combat/view.hpp`):

- **`combat_explain`** — offline GPU/CPU batch driver (`infra::run_actors`) for searching many decisions at once.
- **`combat_lab`** — persistent native GPU/CPU `Session` over JSONL stdin/stdout (`open`, `simulate`, `graph`, `state`, `close`).
- **`wasm/bridge.cpp`** — persistent browser WASM `Session` over Emscripten + ONNX Runtime Web, exposing the exact same
  `session_json` command protocol as `combat_lab` (with `init` to select the checkpoint's encoding and `start_json` to keep
  64-bit RNG seeds intact across JavaScript).

## Native / Python

Build with `make build`, then use from Python:

```python
from apps.combat_inspector import decision, decisions, request
from apps.combat_inspector.lab import Lab

# Offline batch inspection on GPU (set views=True for per-node public board views):
result = decision('/path/to/checkpoint', fight['start'], views=True)
results = decisions('/path/to/checkpoint', [request(f['start'], sims=256) for f in fights])

# Interactive session: auto-search and steer on the same live graph:
with Lab('/path/to/checkpoint') as lab:
    tree = lab.tree(fight['start'], search=dict(sims=64, particles=8, gumbel_scale=0, rollout_mix=0))
    tree.simulate([([0], 0, False), ([1], 0, True)])  # (move_or_path, world[, descend])
    tree.root['moves'][0]['worlds']                   # per-world visits and expectimax value
    tree.state([0], 0, worlds=8)['reaching']          # worlds 0..7 reaching that node
```

Observation and action hashes cross JSON as decimal strings so JavaScript cannot lose 64-bit precision.

## Browser WASM backend

With `.venv` prepared (`make env`) and Emscripten activated:

```sh
source /path/to/emsdk/emsdk_env.sh
make pages-wasm
node apps/combat_inspector/wasm/test_wasm.mjs
```

To host the worker, put `wasm/worker.js` alongside the generated `gumbel.js` and `gumbel.wasm`.
Serve `infra/inference/web/runtime.js` alongside the ONNX Runtime Web `ort.wasm.min.js`,
`ort-wasm-simd-threaded.mjs`, and `ort-wasm-simd-threaded.wasm` from the same runtime release.
For each exported CPU model directory, serve its graph and external data unchanged, and generate its manifest:

```sh
.venv/bin/python -m agents.combat.nn.web_model "$MODEL_DIR" > "$MODEL_DIR/web-model.json"
```

Start the classic worker and send `{id, op: 'load', runtime, model}` with URLs to `runtime.js` and
`web-model.json` (relative URLs resolve against the worker). Send `{id, op: 'inspect', command}` for
ordinary `Session` commands. Replies contain the same `id` and either `result` or `error`. Loading a
new checkpoint resets the C++ inspection session, but reuses the same WASM module. The web adapter
uses the CPU export's value and policy logits. This worker does not publish or change the existing Pages site.
