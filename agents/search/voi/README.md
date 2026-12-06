# Value of Information Search
**Goal:** Develop a statistically valid search algorithm with search depth determined by the existing search tree.

## Bayesian backups

Each state owns an ordered list of action nodes, one per logit when evaluated.
An action has no observation of its own. A deterministic action has one
successor and inherits its value. `Node((1, 2), evaluation)` is shorthand for
`Node(evaluation=evaluation, actions=(ActionNode(1), ActionNode(2)))`.

`bayesian_grid.infer_grid_posterior` uses a fixed log-odds grid. It needs
an evaluated root. Its noise and gap settings are in log-odds, while
means and SDs are in win probability. Exact terminals are supported on
forced chains only. The explorer uses this solver; live search does not.

Chance actions still take the weighted average of their listed outcomes
in win probability. Their weights are fixed; an outcome is not a draw
from a fitted distribution. The explorer gives each outcome equal weight.

For comparison, `infer_probability_grid_posterior` and the adaptive
binary `bayesian_max_backup.infer` retain the probability-space model.
