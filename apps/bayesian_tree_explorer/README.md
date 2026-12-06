# Bayesian tree explorer

Build a tree of states, actions, and chance particles and inspect the Bayesian grid backup posterior.
Inference runs in the browser via Pyodide + NumPy directly from `agents/search/bayesian_tree/bayesian_*.py` and `infer.py` (no backend).

Tree text supports `v=win` / `v=loss` for exact terminals, `world_sd` in `settings`, and optional `# <label>` suffixes on any state or action line (e.g. `action=chance logit=0.8 # Pommel Strike`).

Rebuild and serve from the repo root (bundles `build/voi-wasm/pyodide` if present, otherwise uses the Pyodide CDN):

```sh
make bayesian-tree-web ADDR=127.0.0.1:8008
```

Or stage a static directory for deployment:

```sh
.venv/bin/python -m apps.bayesian_tree_explorer.package_web --out build/bayesian-tree-site
```

Pass `--pyodide build/voi-wasm/pyodide` to bundle Pyodide locally instead of using the CDN. Serve over HTTP(S), not `file://`.
