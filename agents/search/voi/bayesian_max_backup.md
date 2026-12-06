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
independent Gaussian error `n`. The root prior is flat in `theta`, so
the root needs an evaluation.

At a decision state, take the max over the true action values. Log-odds
preserves their order. The winning action inherits the state's value;
all others have a nonnegative log-odds gap below it. Policy logits set
the centers of the Gaussian gap factors. Normalize the gap prior at each
state value, so unevaluated actions do not add evidence about that value.

A lone interior reading is the posterior median. We still report the
mean and SD in win probability, where the mean need not equal the median.
Use the raw NN value logit when available. With only a rounded `0` or `1`,
use the finite reading for `0.01` or `0.99`, respectively. A known terminal
result is exact, not a rounded NN prediction.

## Chance actions

A deterministic action inherits its successor's value. A chance action
has an unknown mean win probability `p` across all possible worlds.
The particles we evaluate are samples, not the whole distribution.

A sampled terminal win contributes likelihood `p`; a loss contributes
`1 - p`. In a nonterminal world, the true value's log-odds are Gaussian
with SD `world_sd`. Choose the location so its mean in win probability
is `p`. Both types of samples have mean `p`; for now we condition on
the sample type and do not infer how often the action ends the fight.

Given `p` and the shared evaluator error `b`, sampled worlds contribute
independent likelihoods. Going down, send each world the action's
outside evidence and its siblings' evidence, not its own. Reused
particles are not new samples. An unevaluated world supplies no
likelihood, and reaching the particle cap does not make `p` exact.
