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


def node_priors(value, full_logits, shortlist, prior_scale, sd_cap):
    """Select top-K actions from full logits, preserving full policy probabilities and excluded mass."""
    l_full = np.asarray(full_logits, dtype=float)
    if not len(l_full):
        return (np.array([], dtype=int), np.array([], dtype=float),
                np.array([], dtype=float), np.array([], dtype=float), 0., 0.)
    pi_full = softmax(l_full)
    order = np.argsort(-l_full, kind='stable')[:int(shortlist)]
    short_logits = l_full[order]
    short_pi = pi_full[order]
    excluded_mass = max(0., 1. - float(short_pi.sum()))
    advantages = float(prior_scale) * (short_logits - float(short_logits[0]))
    sd = prior_action_sd(value, sd_cap)
    return order, short_pi, short_logits, advantages, sd, excluded_mass
