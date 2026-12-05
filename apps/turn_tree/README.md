# Turn tree

Grow a search tree by hand from a turn built in the fight editor's **Build turn →** page. The simulator (WASM) and a
combat network (ONNX Runtime Web) both run in the browser; the server hands out files and runs the Bayesian max
backup from `apps/bayesian_tree_explorer` over the tree.

```sh
make turn-tree-wasm                             # Emscripten active; build/turn-tree-wasm/turn_tree.{js,wasm}
.venv/bin/python -m apps.turn_tree --ort DIR    # http://127.0.0.1:8012/
```

`--ort` holds ONNX Runtime Web's `ort.wasm.min.js` and `ort-wasm-simd-threaded.{mjs,wasm}`. Models are the combat
networks under `--runs` with a float32 CPU export; exports that cast to float16 do not run in ONNX Runtime Web and are
not listed. Fights files are read from anywhere on the machine.

- Click a card: the left panel shows its state and legal moves, with the network's policy.
- **▶** plays a move from that state: the simulator steps it (forced moves follow) and the network values the result.
- Playing it again (**▶** or **+ world**) uses the next world: world 0 is the state itself, world w > 0 the w-th
  redraw of its hidden cards and rolls consistent with what it shows, seeded by that state, so trees replay exactly.
  Each world played is its own state card, even when two worlds look the same.
- Cards show the network's value v (▼ on the bar) and the backup's μ ± sd (tick and band). The URL holds the fights
  file, fight, model, backup settings and tree.

`wasm/bridge.cpp` defines the commands (`init`, `open`, `step`); `wasm/test_wasm.mjs` checks them under Node.
