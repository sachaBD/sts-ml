# Bayesian tree explorer

Build a tree of states, actions, and chance particles and inspect the Bayesian grid backup posterior.

## Local Python server

```sh
.venv/bin/python -m apps.bayesian_tree_explorer.server
```

Open <http://127.0.0.1:8008/>.

## Static browser build (no backend)

The static build runs the exact same Python modules (`agents/search/voi/bayesian_*.py` and `server.handle_request`) in a Web Worker through Pyodide + NumPy, with no duplicated inference code.

Using the Pyodide CDN (tiny static bundle suitable for GitHub Pages):

```sh
.venv/bin/python -m apps.bayesian_tree_explorer.package_web --out build/bayesian-tree-site
```

Or bundling a local Pyodide + NumPy release for offline / LAN hosting (no CDN):

```sh
.venv/bin/python -m apps.bayesian_tree_explorer.package_web \
    --out build/bayesian-tree-site --pyodide build/voi-wasm/pyodide
```

Preview over HTTP(S) (Web Workers and WASM cannot load from `file://`):

```sh
.venv/bin/python -m apps.voi_explorer.serve_web build/bayesian-tree-site
```

When you change the Python inference code or `index.html`, re-run `package_web` to stage a fresh output directory (content-hashed `assets-*` paths bust browser caches automatically).
