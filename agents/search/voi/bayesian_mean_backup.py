"""Weighted mean messages on a uniform midpoint grid."""

import numpy as np


class _MeanStep:
    def __init__(self, bins, new_fraction):
        i = np.arange(bins)
        index = np.clip(i[:, None] + new_fraction * (i - i[:, None]), 0, bins - 1)
        self.lower = index.astype(int)
        self.upper = np.minimum(self.lower + 1, bins - 1)
        self.upper_weight = index - self.lower
        self.lower_weight = 1 - self.upper_weight

    def upward(self, left, right):
        bins = left.shape[1]
        return np.array([
            np.bincount(self.lower.ravel(), (pair * self.lower_weight).ravel(), minlength=bins)
            + np.bincount(self.upper.ravel(), (pair * self.upper_weight).ravel(), minlength=bins)
            for pair in (a[:, None] * b for a, b in zip(left, right))
        ])

    def downward(self, outside, left, right):
        joint = outside[:, self.lower] * self.lower_weight + outside[:, self.upper] * self.upper_weight
        return (np.einsum('bij,bj->bi', joint, right), np.einsum('bij,bi->bj', joint, left))


class MeanBackup:
    def __init__(self, weights, outcome_messages):
        self.messages = outcome_messages
        self.prefix = [outcome_messages[0]]
        prior = np.ones((1, outcome_messages[0].shape[1]))
        uniform = prior.copy()
        total = weights[0]
        self.steps = []
        for weight, message in zip(weights[1:], outcome_messages[1:]):
            total += weight
            step = _MeanStep(prior.shape[1], weight / total)
            self.steps.append(step)
            prior = step.upward(prior, uniform)
            self.prefix.append(step.upward(self.prefix[-1], message))
        # Condition the uniform outcome prior on the action value so it does
        # not add an extra prior on top of the decision state's gap model.
        self.prior = prior
        self.upward = self.prefix[-1] / prior

    def downward(self, outside):
        left = outside / self.prior
        result = []
        for i in reversed(range(len(self.steps))):
            left, right = self.steps[i].downward(left, self.prefix[i], self.messages[i + 1])
            result.append(right)
        return [left, *reversed(result)]
