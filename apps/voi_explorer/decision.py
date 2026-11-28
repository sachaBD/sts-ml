from collections import Counter

from agents.combat.search.voi.table import (
    DEFAULT_INITIAL_SD_CAP, DEFAULT_PRIOR_SCALE, DecisionTable,
)
from agents.combat.search.voi.tree import softmax
from .decision_view import DecisionView


def action_labels(actions):
    names = [' '.join(action.split()) for action in actions]
    counts = Counter(names)
    return [name if counts[name] == 1 else f'{name} [{i+1}]' for i, name in enumerate(names)]


def decision_probes(root, price, budget, *, trace=True, **selector_settings):
    labels = action_labels(root['actions'])
    table = DecisionTable(dict(root, actions=labels), sim_ref=0, **selector_settings)
    view = DecisionView(table, labels, root['value'], softmax(root['logits']).tolist(), budget, price,
                        selector_settings.get('prior_scale', DEFAULT_PRIOR_SCALE),
                        selector_settings.get('initial_sd_cap', DEFAULT_INITIAL_SD_CAP))
    q_calls, s_calls, spent = root['requests'], 0, 0
    observation = None
    frames = []
    while True:
        chosen = table.select(price, budget - spent)
        if trace or chosen is None:
            frames.append(dict(state=view.snapshot(spent, q_calls, s_calls),
                               rows=view.candidates(spent) if trace else [],
                               selected=chosen.key if chosen else None, observation=observation))
        if chosen is None:
            break
        parent_slot = int(table.tree.nodes[chosen.node_id].sim_ref)
        cmd = {'step': {'node': parent_slot, 'action': chosen.action_idx, 'world': chosen.world}}
        result = yield cmd
        next_labels = action_labels(result.get('actions', ()))
        observed, predicted = table.observe_step(
            chosen,
            value=result['value'],
            chance=result['chance'],
            turn=result['turn'],
            actions=next_labels,
            logits=result.get('logits', ()),
            thinking=result.get('thinking', ()),
            state_key=result.get('key'),
            sim_ref=result['slot'],
            terminal=result['terminal'],
        )
        q_calls += result['requests']
        s_calls += len(result.get('path', ()))
        spent += 1
        observation = dict(
            id=chosen.key, label=chosen.path, depth=chosen.depth, world=chosen.world,
            command=cmd, observation=observed, predicted=predicted,
            path=result.get('path', ()), terminal=result['terminal'], requests=result['requests'],
        )
    shortlisted = set(table.actions)
    excluded = [label for i, label in enumerate(labels) if i not in shortlisted]
    return (dict(turn=root['turn'], step=root['step'], frames=frames, excluded=excluded, combat=root['combat']),
            table.best_move(), q_calls)
