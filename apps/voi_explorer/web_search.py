"""Run the same probe selector against an asynchronous browser combat session."""
import json

from .inspection import inspect


async def search(bridge, root, raw_settings, operation, checkpoint, detail='full'):
    if operation not in ('rerun', 'inspect', 'action', 'turn'):
        raise ValueError('invalid operation')
    played = []
    start_turn = root['turn']
    while True:
        probes = inspect(root, raw_settings, checkpoint=checkpoint, backend='onnx-web', detail=detail)
        try:
            command = next(probes)
            while True:
                result = json.loads(await bridge(json.dumps(command)))
                command = probes.send(result)
        except StopIteration as done:
            report = done.value
        if operation == 'inspect':
            return root, report
        reply = dict(native=True, live=True, played=played, **report)
        if operation == 'rerun' or (played and (operation == 'action' or root['turn'] != start_turn)):
            return root, reply
        move = report['recommended_action']
        played.append(report['actions'][move]['label'])
        root = json.loads(await bridge(json.dumps(dict(play=move))))
        if 'win' in root:
            return root, dict(reply, terminal=root)


def deck_start(state_json, deck, card_count):
    state = json.loads(state_json)
    if not isinstance(deck, list) or not 1 <= len(deck) <= 80:
        raise ValueError('Expected 1–80 cards')
    for card in deck:
        if (not isinstance(card, dict) or type(card.get('id')) is not int or not 0 < card['id'] < card_count
                or type(card.get('upgraded')) is not bool or type(card.get('misc')) is not int
                or not 0 <= card['misc'] <= 32767):
            raise ValueError('Cards need a valid id, upgraded flag, and misc value')
    if deck != state['draw']:
        state['draw'] = deck
        state['bottled'] = [-1, -1, -1]
    return json.dumps(state)
