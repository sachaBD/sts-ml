# Bayesian Max Backup

The NN evaluates a state. We use those evaluations as evidence about
unknown true win probabilities, rather than taking the max of the NN
scores. See [Search Tree](search_tree.md) for the tree structure.

## Log-odds backup

Let `x` be the true win probability, `theta = logit(x)`, and `v` the NN
estimate. At every observed state:

```
logit(v) = theta + b + n
```

`b` is a shared Gaussian error with SD `shared_sd`. Each state has its own
independent Gaussian error `n`. The root prior is flat in `theta`, so
the root needs an evaluation.

Each successor draws its own `b`, correlated with its state's:

```
b_successor = rho * b_state + eta,    eta ~ N(0, (1 - rho^2) * shared_sd^2)
```

`rho` is `chance_correlation` for each sampled world of a chance action
and `deterministic_correlation` for a deterministic successor. Every `b`
keeps SD `shared_sd`, and two states' errors correlate by the product of
the `rho`s on the path between them. With both at `1` the whole tree
shares one `b`. In StS, turn ends are chance actions, so
`chance_correlation` lets evaluator error fade across turns. A lower
`deterministic_correlation` gives siblings at a deterministic fork
partly independent errors, which makes their comparison noisier.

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
with an unknown spread. Choose the location so its mean in win probability
is `p` at each spread. Both types of samples have mean `p`; for now we condition on
the sample type and do not infer how often the action ends the fight.

Each action shares one spread across its worlds. Start with three candidate
SDs: `0.5`, `1`, and `2` times `world_sd`, with prior weights `0.25`, `0.5`,
and `0.25`. Multiply the world likelihoods at fixed action value, spread,
and shared evaluator error `b`, then average over spread. The explorer
shows the posterior mean spread of nonterminal worlds in log-odds. This is
not uncertainty about the action's mean win probability. Shared NN error
still limits how well multiple readings can pin down that mean. A larger
`world_sd` widens the grid; check resolution on wide grids.

Going down, exclude a world's own evidence before averaging over spread.
Reused particles are not new samples. An unevaluated world supplies no
likelihood, and reaching the particle cap does not make `p` exact.

## Transpositions

Different action sequences can reach the same state, for example two
orders of the same card plays, or two copies of one card. That state has
one true value and at most one reading, however many actions lead to it,
so the tree stores it once and its actions share it as a successor. The
graph stays acyclic: a move back to an earlier state is a leaf reading.

Shared successors make the graph loopy. Inference stays exact by
conditioning on each shared state's value. Messages between a shared
state and its closest dominator (the nearest state on every path from
the root to it) carry one extra axis for that value, summed out at the
dominator. The first action to reach the state, in parent-first order,
carries its readings, subtree and shared error; every other action ties
its own value to that one.

Each conditioned value multiplies a message's size by the number of
value bins, and overlapping shared states multiply again. Inference
refuses messages above `2^25` cells. A shared state's `b` drifts from its
first parent's. With `deterministic_correlation = 1`, which parent comes
first does not change the result.

The Gaussian solver (`bayesian_gaussian`) conditions the same way, with
each shared value one more Gaussian variable. It cannot represent a value
that equals a shared state's with some probability and is otherwise
spread, so it is least accurate where two paths can both end at the
shared state's value.
