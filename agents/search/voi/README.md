# Value of Information Search
**Goal:** Develop a statistically valid search algorithm with search depth determined by the existing search tree.

## Bayesian max backup

Each state owns an ordered list of action nodes, one per logit when evaluated.
An action has no observation of its own. A deterministic action has one
successor and takes its value. A chance action holds sampled worlds:
`ActionNode(2, 3, chance=True)`. `Node((1, 2), evaluation)` is shorthand for
`Node(evaluation=evaluation, actions=(ActionNode(1), ActionNode(2)))`.

Pass a `Tree` and `Settings` to `bayesian_grid.infer_grid`. It returns a
tuple of `Estimate(mean, sd)` in win probability, in node ID order;
`infer_grid_posterior` adds the actions and the grid masses. Neither is
wired into live search.

The grid is even in log-odds around the root's evaluation, so the root must
be evaluated, and every scale in `Settings` is in log-odds. For a resolution
check, compare results at `value_bins=256` and `value_bins=512`; the grid has
no error bound. Shared child nodes are not supported.

See [Bayesian Max Backup](bayesian_max_backup.md) for the model.
