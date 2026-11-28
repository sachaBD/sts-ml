"""Run the same probe selector against an asynchronous browser combat session."""
import json

from .decision import decision_probes
from .live_combat import settings, search_options


async def search(bridge, root, raw_settings, operation):
    if operation not in ('rerun', 'action', 'turn'):
        raise ValueError('invalid operation')
    config = search_options(settings(raw_settings))
    played = []
    start_turn = root['turn']
    while True:
        probes = decision_probes(root, **config)
        try:
            command = next(probes)
            while True:
                result = json.loads(await bridge(json.dumps(command)))
                command = probes.send(result)
        except StopIteration as done:
            replay, move, _ = done.value
        reply = dict(native=True, live=True, played=played, **replay)
        if operation == 'rerun' or (played and (operation == 'action' or root['turn'] != start_turn)):
            return root, reply
        played.append(replay['frames'][-1]['state']['move'])
        root = json.loads(await bridge(json.dumps(dict(play=move))))
        if 'win' in root:
            return root, dict(reply, terminal=root)


def deck_start(start_json, deck, card_count):
    start = json.loads(start_json)
    if not isinstance(deck, list) or not 1 <= len(deck) <= 80:
        raise ValueError('Expected 1–80 cards')
    for card in deck:
        if (not isinstance(card, dict) or type(card.get('id')) is not int or not 0 < card['id'] < card_count
                or type(card.get('upgraded')) is not bool or type(card.get('misc')) is not int
                or not 0 <= card['misc'] <= 32767):
            raise ValueError('Cards need a valid id, upgraded flag, and misc value')
    if deck != start['deck']:
        start['deck'] = deck
        start['bottled'] = [-1, -1, -1]
    return json.dumps(start)
