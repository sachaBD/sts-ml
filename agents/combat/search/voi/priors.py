"""Policy and value anchors shared by both search selectors."""
from math import sqrt

import numpy as np

from .tree import softmax

DEFAULT_PRIOR_SCALE = .03
DEFAULT_INITIAL_SD_CAP = .06
DEFAULT_GAP_SD_FLOOR_RATIO = .25
DEFAULT_SHORTLIST = 4
DEFAULT_PROBE_SD = .08


def prior_action_sd(value, sd_cap, floor_ratio=DEFAULT_GAP_SD_FLOOR_RATIO):
    """Stationary immediate action SD: Bernoulli scaling with a nonterminal epistemic gap-SD floor."""
    cap = max(0., float(sd_cap))
    if cap == 0.:
        return 0.
    v = min(1., max(0., float(value)))
    bern_sd = 2. * cap * sqrt(v * (1. - v))
    floor_sd = max(0., float(floor_ratio)) * cap
    return min(.5, max(floor_sd, bern_sd))


def shortlist_policy(full_logits, limit):
    """Retain top actions without renormalizing away the skipped policy mass."""
    logits = np.asarray(full_logits, dtype=float)
    order = np.argsort(-logits, kind='stable')[:int(limit)]
    priors = softmax(logits)[order]
    excluded_mass = max(0., 1. - float(priors.sum())) if len(logits) else 0.
    return order, priors, logits[order], excluded_mass


def node_priors(value, full_logits, shortlist, prior_scale, sd_cap):
    order, priors, logits, excluded_mass = shortlist_policy(full_logits, shortlist)
    advantages = float(prior_scale) * (logits - float(logits[0])) if len(logits) else logits
    sd = prior_action_sd(value, sd_cap) if len(logits) else 0.
    return order, priors, logits, advantages, sd, excluded_mass
