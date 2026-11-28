from environments.combat.card_duel import INTENTS, OPEN, RESPOND, margin, value

from agents.combat.search.voi.tree import softmax


def Q(s):
    if s.phase == 'Open':
        attack = s.attack_probability
        estimates = [sum(p * max(value(margin(a, i, r)) for r in RESPOND)
                         for i, p in zip(INTENTS, (attack, 1 - attack))) for a in OPEN]
        return max(estimates), softmax([v / .15 for v in estimates]).tolist()
    if s.phase == 'Respond':
        scores = [margin(s.opener, s.intent, r) for r in RESPOND]
        return value(max(scores)), softmax(scores).tolist()
    if s.phase == 'Next turn':
        return value(s.score), []
    raise ValueError('no evaluation at a forced or terminal state')


def thinking(s):
    """Public-state search gain forecast across [8, 24, 64, 160] step checkpoints."""
    v, p = Q(s)
    if len(p) <= 1:
        return ()
    tension = 0.24 * v * (1. - v) * (1. - max(p))
    return (0.35 * tension, 0.75 * tension, 0.95 * tension, tension)
