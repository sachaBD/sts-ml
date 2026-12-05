# Value of Information Search
**Goal:** Develop a statistically valid search algorithm with search depth determined by the existing search tree.

## Comparing deterministic Bayesian backups

Each state owns an ordered list of action nodes, one per logit when evaluated.
A deterministic action has one successor and inherits its value; it has no
observation of its own. `Node((1, 2), evaluation)` is shorthand for
`Node(evaluation=evaluation, actions=(ActionNode(1), ActionNode(2)))`.

Pass the same `Tree` and `Settings` to `bayesian_max_backup.infer` (adaptive,
up to two children per node) and `bayesian_grid.infer_grid` (fixed grid, any
arity). The grid returns a tuple of `Estimate(mean, sd)` in node ID order;
the adaptive solver returns its estimates alongside convergence status.
Neither is wired into live search.

The grid uses the adaptive solver's binary prior, extended at wider forks by
factoring the gaps to the winning child. It does not use an independent
uniform prior for every leaf. For a resolution check, compare results at
`value_bins=128, bias_bins=128` and `value_bins=256, bias_bins=256`; the grid
has no adaptive error bound. Chance edges and shared child nodes are not
supported by either solver.
