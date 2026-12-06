# Turn tree

Grow a combat search tree by hand from a `CombatState` fights file, using the browser WASM simulator, ONNX Runtime Web, and the Bayesian grid backup (`apps/bayesian_tree_explorer`).

```sh
make turn-tree-wasm                             # Emscripten active
.venv/bin/python -m apps.turn_tree --ort DIR    # http://127.0.0.1:8012/
```

`--ort` points to ONNX Runtime Web (`ort.wasm.min.js`, `ort-wasm-simd-threaded.{mjs,wasm}`). Only float32 CPU exports are listed (ORT Web's CPU backend cannot run float16 casts).
