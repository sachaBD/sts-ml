# Bayesian Max Backup

Ordinary max backup takes the largest child estimate. Here we apply max
to the unknown true values instead, and use the noisy NN evaluations at
the parent and its children as evidence about those values. The
evaluator's errors can be shared across the tree.

The goal here is to estimate node values and quantify our uncertainty
about them. Using that uncertainty to decide where to search next is a
separate step.

See [Search Tree](serach_tree.md) for terminology and notation.

## Why log-odds
Win probabilities live in `[0, 1]`. Gaussian noise on that scale has to be
cut off at the ends, and a uniform prior on it pulls every evaluation
toward 0.5: a single `v = 0.999` came back as `0.887`. So we model
everything in log-odds:
```
theta = logit(x)
```
Nothing is cut off, and the same error means the same thing at 0.5 and
at 0.999. We only go back to win probability for the reported mean and
SD, and for averaging over worlds, which is linear in win probability.

## Two deterministic moves
Let's take the case where we have this tree:
```
S_0 : V_0
 a_1 -> S_1 : V_1
 a_2 -> S_2: V_2

x_n = unknown true win probability at state s_n,  theta_n = logit(x_n).
v_n = observed NN evaluation at state s_n.
```

All nodes are deterministic so our goal is max backup. Log-odds keep
order, so:
`theta_0 = max(theta_1, theta_2)`

Observation equations:
```
logit(v_0) = theta_0 + b + n_0
logit(v_1) = theta_1 + b + n_1
logit(v_2) = theta_2 + b + n_2
```
where `b` is an error shared by every evaluation in the tree and `n_i`
is the residual local node error. Both are zero-mean Gaussian, with SDs
`sigma_b` (`shared_sd`) and `sigma_n` (`node_sd`).

### Priors

The root's prior is flat in log-odds. The winning child equals its parent.
Each losing child sits a gap `d >= 0` below it:
```
theta_loser = theta_parent - d
d ~ Gaussian(centre = logit_gap_scale * (l_winner - l_loser), sd = gap_sd), cut at 0
```
where `l` are the parent's policy logits. The gap's range does not depend
on the parent, so the prior looks the same at every height.

### The invariant

Every piece above is unchanged by a shift in log-odds. So shifting every
evaluation by `c` shifts every posterior by exactly `c`. In particular a
lone evaluation, or any number of identical ones along a forced chain,
has posterior median exactly `v`. There is no pull toward 0.5.

The flat prior is improper, so the root must be evaluated.

## Chance moves
A chance action's outcomes are worlds we sampled, not all the worlds there
are. Each world is a draw around the action's location `lambda`:
```
theta_world = lambda + w,   w ~ Gaussian(0, world_sd)
```
The action's value is the mean win probability over worlds:
```
x_action = E_w[expit(lambda + w)]
```
This is increasing in `lambda`, so the action takes part in its parent's
max like any other. One world leaves the action uncertain by `world_sd`,
and more worlds narrow it.

### Parameters required

We need to estimate:
`\sigma_b` - the standard deviation of the shared error
`\sigma_n` - the standard deviation of the node-specific error

To estimate these take many subtrees
```
e_1 = logit(v_1) - logit(x^~_1)
e_2 = logit(v_2) - logit(x^~_2)
```
Where `x^~_i` is an estimate of `x_i` from max backup over a large search tree.
Then
```
\sigma_b**2 = Cov(e_1, e_2)
\sigma_n**2 = Var(e_1 - e_2)/2
```
`sigma_b` is how the errors move together.
`sigma_n` is how the errors differ from each other.

`world_sd` is the spread of sibling worlds' values, in log-odds.

**Example:**
We draw the estimates:
```
v_0 = 0.60
v_1 = 0.59
v_2 = 0.90
```
with equal policy logits, and assume:
```
\sigma_b = 0.40,  \sigma_n = 0.40,  gap_sd = 0.80
```

For a given `(theta_0, theta_1, theta_2, b)` the weight is the prior times
the three Gaussian node-error densities:
```
prior(theta_1, theta_2 | theta_0) * exp(-b^2 / (2*sigma_b^2)
    - sum_i (logit(v_i) - theta_i - b)^2 / (2*sigma_n^2))
```
Sum it over an even log-odds grid for each `theta` and for `b`, then report
the mean and SD of `x = expit(theta)`:
```
xhat_0 ≈ 0.763
xhat_1 ≈ 0.620
xhat_2 ≈ 0.762
```
The parent follows its best child up from `0.60`. The worse child is lifted
a little, because the gap prior ties it to its parent.
