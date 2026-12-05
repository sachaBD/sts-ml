# VOI one-page explainer

From the repository root:

```sh
.venv/bin/python -m apps.voi_explorer.one_page.server
```

Open <http://127.0.0.1:8005/>. Use `--host 0.0.0.0` only on a trusted network;
the local server has no authentication.

The demo uses the three recorded fights from the native [VOI audit](../AUDIT_RUNBOOK.md).
It expects the recorded reports at `runs/voi-inspection-745fbec/` and their matching
frozen starts under `runs/benchmark/act2-other-bosses-full-corpus-v1/`. Recompute
also requires the native `voi_combat_bridge` and the audit's exported CPU model
at `runs/benchmark/unified-filter/cpu-model/`. No reports, fight starts, or weights
are served as static files or committed with the page.

**Load Fight** opens a saved decision. **Recompute** applies edited parameters at
the same recorded action prefix using the installed native search; results can
differ from the historical trace even with the original settings. Click an
underlined value for its equation, and hover or focus a symbol for its definition.
