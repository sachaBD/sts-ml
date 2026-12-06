# Bayesian tree explorer

Build a tree of states, actions, and chance particles and inspect the Bayesian backup posterior.
**Settings → solver** picks the grid backup or its Gaussian approximation (`bayesian_gaussian`); the Gaussian solver
needs an NN value at every state except won or lost worlds, and does not support links.

To add a transposition, select an action and **Link** it to an existing state. In the tree text, `link=N` on an action line
names the state by the card number it gets when the text is loaded.
Inference runs in the browser via Pyodide + NumPy directly from `agents/search/bayesian_tree/bayesian_*.py` and `infer.py` (no backend).
The Gaussian solver also loads SciPy, on first use.

Rebuild and serve from the repo root (bundles `build/voi-wasm/pyodide` if present, otherwise uses the Pyodide CDN):

```sh
make bayesian-tree-web ADDR=127.0.0.1:8008
```

Or stage a static directory for deployment:

```sh
.venv/bin/python -m apps.bayesian_tree_explorer.package_web --out build/bayesian-tree-site
```

Pass `--pyodide build/voi-wasm/pyodide` to bundle Pyodide locally instead of using the CDN. Serve over HTTP(S), not `file://`.
