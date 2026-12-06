"""Weighted mean messages on a midpoint grid."""

from math import log, log1p

import numpy as np


class _MeanStep:
    def __init__(self, bins, new_fraction, log_odds):
        if log_odds is None:
            i = np.arange(bins)
            index = np.clip(i[:, None] + new_fraction * (i - i[:, None]), 0, bins - 1)
            self.lower = index.astype(int)
            self.upper = np.minimum(self.lower + 1, bins - 1)
            self.upper_weight = index - self.lower
        else:
            # Average probabilities, then find the result on the log-odds grid.
            # Work with log probabilities of both outcomes to retain tail precision.
            left = log1p(-new_fraction) if new_fraction < 1. else -np.inf
            right = log(new_fraction) if new_fraction > 0. else -np.inf

            def log_average(log_prob):
                return np.logaddexp(log_prob[:, None] + left, log_prob + right)

            mean = log_average(-np.logaddexp(0., -log_odds)) - log_average(-np.logaddexp(0., log_odds))
            self.upper = np.clip(np.searchsorted(log_odds, mean), 1, bins - 1)
            self.lower = self.upper - 1
            lower, upper = log_odds[self.lower], log_odds[self.upper]
            mean = np.clip(mean, lower, upper)
            # Interpolate in probability so projection preserves the mean.
            ratio = np.exp((mean - upper) + (np.logaddexp(0., upper) - np.logaddexp(0., mean)))
            self.upper_weight = ratio * np.expm1(lower - mean) / np.expm1(lower - upper)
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
    def __init__(self, weights, outcome_messages, *, log_odds=None):
        bins = outcome_messages[0].shape[1]
        uniform = np.ones((1, bins))
        if log_odds is not None:
            # A uniform outcome prior in probability has density dx/dtheta on this grid.
            log_density = -np.logaddexp(0., -log_odds) - np.logaddexp(0., log_odds)
            uniform = np.exp(log_density - log_density.max())[None, :]
        self.messages = [message * uniform for message in outcome_messages]
        self.uniform = uniform
        self.prefix = [self.messages[0]]
        prior = uniform
        total = weights[0]
        self.steps = []
        for weight, message in zip(weights[1:], self.messages[1:]):
            total += weight
            step = _MeanStep(bins, weight / total, log_odds)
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
        return [message * self.uniform for message in (left, *reversed(result))]
