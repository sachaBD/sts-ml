from apps.voi_combat.client import exchange

from .decision import action_labels
from .inspection import search_options
from .record_combat import record_decision


def search(proc, root, config):
    return record_decision(proc, root, **search_options(config))[:2]


def restore_prefix(proc, start, prefix):
    root = exchange(proc, start)
    for decision in prefix:
        frames = decision['frames']
        initial = frames[0]['state']
        labels = action_labels(root.get('actions', []))
        if (root.get('step') != decision['step'] or root.get('turn') != decision['turn']
                or root.get('value') != initial['root_value'] or root.get('requests') != initial['q_calls']
                or set(labels) != set(initial['prior'])):
            raise ValueError('Recording does not match the live model or fight start')
        for previous, frame in zip(frames, frames[1:]):
            obs = frame['observation']
            result = exchange(proc, obs['command'])
            if (abs(result['value'] - obs['observation']) > 1e-12 or
                    result['requests'] != frame['state']['q_calls'] - previous['state']['q_calls']):
                raise ValueError('Recorded step does not match the live model')
        root = exchange(proc, {'play': labels.index(frames[-1]['state']['move'])})
    return root


def play_branch(proc, start, decisions, origin, history, config, operation):
    root = restore_prefix(proc, start, decisions[:origin])
    target = decisions[origin]
    if (root.get('step') != target['step'] or root.get('turn') != target['turn']
            or root.get('combat') != target.get('combat')
            or root.get('value') != target['frames'][0]['state']['root_value']
            or root.get('requests') != target['frames'][0]['state']['q_calls']):
        raise ValueError('Could not restore the selected recorded position')
    for committed in history:
        if 'win' in root:
            raise ValueError('Fight already ended')
        _, move = search(proc, root, committed)
        root = exchange(proc, {'play': move})
    if 'win' in root:
        raise ValueError('Fight already ended')
    turn = root['turn']
    replay, move = search(proc, root, config)
    played = []
    while operation != 'rerun':
        played.append(replay['frames'][-1]['state']['move'])
        saved = {k: v for k, v in config.items() if k != 'scorer'}
        history.append(saved)
        root = exchange(proc, {'play': move})
        if 'win' in root:
            return dict(native=True, live=True, history=history, terminal=root, played=played, **replay)
        replay, move = search(proc, root, config)
        if operation == 'action' or root['turn'] != turn:
            break
    return dict(native=True, live=True, history=history, played=played, **replay)
