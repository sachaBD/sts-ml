# Bayesian Max Backup

Ordinary max backup takes the largest child estimate. Here we apply max
to the unknown true values instead, and use the noisy NN evaluations at
the parent and both children as evidence about those values. We start with
two deterministic moves and allow the evaluator's errors to be shared
across the subtree.

The goal here is to estimate node values and quantify our uncertainty
about them. Using that uncertainty to decide where to search next is a
separate step.

See [Search Tree](serach_tree.md) for terminology and notation.

## Two deterministic moves
Let's take the case where we have this tree:
```
S_0 : V_0
 a_1 -> S_1 : V_1
 a_2 -> S_2: V_2

x_n = unknown true win probability at state s_n.
v_n = observed NN evaluation at state s_n.
```

All nodes are deterministic so our goal is max backup:
`x_0 = max(x_1, x_2)`

Observation equations:
```
v_0 = max(x_1, x_2) + \epsilon_0
v_1 = x_1 + \epsilon_1
v_2 = x_2 + \epsilon_2
```
Where `\epsilon_i` is the unknown evaluator error of `V(s_n)`.

Lets assume that our estimator gives the same bias for nodes of the sub-tree. So we can express error as:
```
e_i = b + n_i
```
where `b` is a shared loca-tree error and `n_i` is the residual local node error.

Given this assumption we can provide a better estimate for each value as:

```
v_0 = max(x_1, x_2) + b + n_0
v_1 = x_1 + b + n_1
v_2 = x_2 + b + n_2
```
We have unknowns `x_1, x_2 and b`.

```
n_i = v_i - x_i - b
```

Let `D = (v_0, v_1, v_2)`. The `n_i` are iid, so they have the same density `f`.
```
p(x_1, x_2, b | D) ∝ p(x_1, x_2, b) f(n_0) f(n_1) f(n_2)
```

For point estimates, use the posterior means:
```
xhat_1 = E[x_1 | D]
xhat_2 = E[x_2 | D]
xhat_0 = E[max(x_1, x_2) | D]
```

### Parameters required

We need to estimate:
`\sigma_b` - the standard deviation of the shared subtree error
`\sigma_n` - the standard deviation of the node-specific error

To estimate this take many subtrees
```
e_1 = v_1 - x^~_1
e_2 = v_2 - x^~_2
```
Where `x^~_i` is an estimate of `x_i` from max backup over a large search tree.
Then
```
\sigma_b**2 = Cov(e_1, e_2)
\sigma_n**2 = Var(e_1 - e_2)/2
```
`sigma_b` is how the errors move together.
`sigma_n` is the erros differ from each other.

### distributions

We assume `x_1` and `x_2` are iid draws from `Uniform(0, 1)`.
There is one shared error `b` per subtree. It is zero-mean Gaussian
with standard deviation `sigma_b`, independent of `x_1` and `x_2`.
The node errors `n_i` are iid zero-mean Gaussian with standard deviation
`sigma_n`, independent of `b` and of the child values.

**Example:**
We draw the estimates:
```
v_0 = 0.60
v_1 = 0.59
v_2 = 0.90
```
And have already assumed:
```
\sigma_b = 0.10
\sigma_n = 0.1
```

For a given pair `(x_1, x_2)`, the three errors before accounting for `b` are:
```
r_0 = v_0 - max(x_1, x_2) = 0.6 - max(x_1, x_2)
r_1 = v_1 - x_1 = 0.59 - x_1
r_2 = v_2 - x_2 = 0.90 - x_2
```

For a given `b`, the node-specific errors are `n_i = r_i - b`.
Multiply the Gaussian density for `b` by the three Gaussian node-error
densities. Dropping factors that are constant across child pairs, the
weight for `(x_1, x_2, b)` is:
```
exp(-b^2 / (2*sigma_b^2)
    - ((r_0-b)^2 + (r_1-b)^2 + (r_2-b)^2) / (2*sigma_n^2))
```

To integrate over `b`, expand the exponent and complete the square:
```
S = r_0 + r_1 + r_2
Q = r_0^2 + r_1^2 + r_2^2
A = 1/sigma_b^2 + 3/sigma_n^2
B = S/sigma_n^2

exponent = -Q/(2*sigma_n^2) - A*b^2/2 + B*b
         = -A*(b - B/A)^2/2 - Q/(2*sigma_n^2) + B^2/(2*A)
```
The first term integrates to the same factor for every child pair:
```
integral over b of exp(-A*(b - B/A)^2/2) = sqrt(2*pi/A)
```
That factor cancels in normalization, leaving the pair weight:
```
w(x_1, x_2) = exp(-Q/(2*sigma_n^2) + B^2/(2*A))
```

The prior is uniform over the unit square, so normalize by dividing by
the total weight there. In the equations below, every double integral
is over `0 <= x_1 <= 1` and `0 <= x_2 <= 1`:
```
Z = integral integral w(x_1, x_2) dx_1 dx_2
p(x_1, x_2 | D) = w(x_1, x_2) / Z

xhat_0 = (integral integral max(x_1, x_2) * w dx_1 dx_2) / Z ≈ 0.748
xhat_1 = (integral integral x_1 * w dx_1 dx_2) / Z          ≈ 0.579
xhat_2 = (integral integral x_2 * w dx_1 dx_2) / Z          ≈ 0.746
```

## Log-odds backup

The probability-space model gives a lone reading of `1.0` a mean of
`0.887` with both noise SDs at `0.10`. The likelihood peaks at `1`,
but the value cannot be above `1`. No search evidence caused that change.

Instead, let `theta = logit(x)` and use `logit(v) = theta + b + n` at
all depths. The root prior is flat in `theta`, so the root needs a
reading. At a fork, the winning child inherits the parent's value;
the other children have nonnegative log-odds gaps below it. Normalize
the gap prior at each parent value so unevaluated actions do not add
evidence about the parent's value. Max backup is unchanged: logit
preserves the ordering of values.

A lone interior reading is the posterior median. We still report the
mean and SD in win probability, where the mean need not equal the
median. Use the raw NN value logit when available. With only a rounded
`0` or `1`, use the finite reading for `0.01` or `0.99`, respectively.
An explicitly known win or loss is exact, not an NN reading.

At a chance action, average the outcomes in win probability, not in
log-odds. Then put the resulting action value back on the grid. The
same weights and interpolation are used on both passes.
