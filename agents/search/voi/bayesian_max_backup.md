# Bayesian Max Backup

The NN evaluates a state. We use those evaluations as evidence about
unknown true win probabilities, rather than taking the max of the NN
scores. See [Search Tree](serach_tree.md) for the tree structure.

## Log-odds backup

Let `x` be the true win probability, `theta = logit(x)`, and `v` the NN
estimate. At every observed state:

```
logit(v) = theta + b + n
```

`b` is a shared Gaussian error for the tree. Each state has its own
independent error `n`: Gaussian, except that a small share (`miss_prob`)
is a wide Cauchy. The NN sometimes misses a forced line entirely; without
that share, one misread state would move `b`, and with it every other
reading. The root prior is flat in `theta`, so the root needs an
evaluation.

At a decision state, take the max over the true action values. Log-odds
preserves their order. The winning action inherits the state's value;
all others have a nonnegative log-odds gap below it. Policy logits set
the centers of the Gaussian gap factors. A small share of each gap
(`blunder_prob`) is a wide half-Cauchy instead: some moves are simply bad.
Without it, a losing move far below the best one drags the state's value
down toward it. Normalize the gap prior at each state value, so unevaluated
actions do not add evidence about that value.

A lone interior reading is the posterior median. We still report the
mean and SD in win probability, where the mean need not equal the median.
Use the raw NN value logit when available. With only a rounded `0` or `1`,
use the finite reading for `0.01` or `0.99`, respectively. A known terminal
result is exact. The grid's bottom and top cells hold every value beyond
it, so a loss sits in the bottom cell and a win in the top one, anywhere
in the tree.

## Chance actions

An action with one outcome inherits its value. For more than one outcome,
use the weighted mean of their true **win probabilities**, not their
log-odds, then put that action value back on the grid. The weights describe
the listed outcomes; we do not infer them from a sample.

Condition the outcome prior on the action's mean so it does not add a
second prior on the action value. The downward pass uses the same mean and
weights, but excludes the target outcome's own evidence: that evidence is
included when forming its posterior, not before.
