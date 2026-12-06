# Bayesian Tree Search

Bayesian backups estimate node values and uncertainty from noisy evaluations.
How to use those estimates to decide where to search next is a separate question.

## Bayesian backups

Each state owns an ordered list of action nodes, one per logit when evaluated.
An action has no observation of its own. A deterministic action has one
successor and inherits its value. `Node((1, 2), evaluation)` is shorthand for
`Node(evaluation=evaluation, actions=(ActionNode(1), ActionNode(2)))`.

`bayesian_grid.infer_grid_posterior` uses a fixed log-odds grid. It needs
an evaluated root. Its noise and gap settings are in log-odds, while
means and SDs are in win probability. Exact terminals are supported as sampled
worlds and on forced chains. The explorer uses this solver; live search does not.

`bayesian_incremental.IncrementalTree` gives the same posteriors on a tree that grows one
state at a time. It keeps each state's upward message, so adding a state recomputes only
its ancestors, and computes a state's posterior on demand from the root down. Its grid
is fixed when the tree is made. It does not yet support transpositions or exact terminals
outside sampled worlds.

A deterministic action inherits its successor's value. A chance action
infers its value from sampled worlds, not a fixed list of outcomes. A
single sample is still a chance action: use `ActionNode(1, sampled=True)`.

Actions may share a successor: a transposition. See
[Transpositions](bayesian_max_backup.md#transpositions).
