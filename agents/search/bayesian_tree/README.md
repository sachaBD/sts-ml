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

`bayesian_gaussian.infer_gaussian_posterior` approximates the same posterior with a Gaussian
over each state's value and the shared error, by expectation propagation. It stores a few
numbers per state instead of a grid. A choice between actions and a chance action's worlds
are matched by their mean and covariance, so a belief with two peaks loses its shape. Every
state needs an NN reading, except exact terminals sampled by a chance action. Transpositions
are handled as on the grid, with each open shared state's value as one more Gaussian variable.
Quadrature grows twelvefold per variable; a factor needing more than five is refused.

A deterministic action inherits its successor's value. A chance action
infers its value from sampled worlds, not a fixed list of outcomes. A
single sample is still a chance action: use `ActionNode(1, sampled=True)`.

Actions may share a successor: a transposition. See
[Transpositions](bayesian_max_backup.md#transpositions).
