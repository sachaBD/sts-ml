# Bayesian tree explorer

Build a tree of states, actions, and chance particles and inspect the Bayesian grid backup posterior.

## Local Python server

```sh
.venv/bin/python -m apps.bayesian_tree_explorer.server
```

Open <http://127.0.0.1:8008/>.

## Static browser build (no backend)

The static build runs the exact same Python modules (`agents/search/voi/bayesian_*.py` and `server.handle_request`) in a Web Worker through Pyodide + NumPy, with no duplicated inference code.

Rebuild and launch from the repo root (uses `build/voi-wasm/pyodide` if present, otherwise the Pyodide CDN):

```sh
make bayesian-tree-web ADDR=127.0.0.1:8008
```

Or stage manually for deployment (e.g. GitHub Pages):

```sh
.venv/bin/python -m apps.bayesian_tree_explorer.package_web --out build/bayesian-tree-site
```

To bundle a local Pyodide + NumPy release for offline / LAN hosting (no CDN), add `--pyodide build/voi-wasm/pyodide`. Serve over HTTP(S), not `file://`.

When you change the Python inference code or `index.html`, re-run `make bayesian-tree-web` or `package_web` (content-hashed `assets-*` paths bust browser caches automatically).
