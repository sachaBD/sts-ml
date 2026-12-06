"""Keep a fight's custom turn consistent when its fight start is edited."""
import copy

from environments.combat.start_edits import problems

MAX_HAND_SIZE = 10
REMOVE_ORDER = ('draw', 'discard', 'hand', 'exhaust')
UPGRADE_ORDER = ('hand', 'draw', 'discard', 'exhaust')


def _card_token(card):
    return {'id': card['id'], 'upgraded': bool(card['upgraded'])}


def _pop_card(turn, target, piles):
    for pile in piles:
        for i, card in enumerate(turn[pile]):
            if card['id'] == target['id'] and bool(card['upgraded']) == target['upgraded']:
                return turn[pile].pop(i)
    return None


def _apply_status_delta(before, after, target):
    for name in set(before) | set(after):
        delta = after.get(name, 0) - before.get(name, 0)
        if not delta:
            continue
        updated = target.get(name, 0) + delta
        if updated:
            target[name] = updated
        else:
            target.pop(name, None)


def sync_turn(old_start, new_start, saved_turn, op, args, turns):
    """Apply a fight-start edit to a fight's saved turn so both stay coherent."""
    if saved_turn is None:
        return None
    updated = copy.deepcopy(saved_turn)
    new_valid = not problems(new_start)
    old_valid = not problems(old_start)

    if op == 'set_field':
        field = args['field']
        if field == 'hp':
            updated['player']['hp'] = max(1, min(new_start['hp'], updated['player']['max_hp']))
        elif field == 'max_hp':
            updated['player']['max_hp'] = max(1, new_start['max_hp'])
            updated['player']['hp'] = min(updated['player']['hp'], updated['player']['max_hp'])
        elif field in ('encounter', 'ascension', 'burning_elite_buff') and new_valid:
            updated['monsters'] = turns.build(new_start)['turn']['monsters']
    elif op == 'add_card':
        updated['draw'].append(_card_token(new_start['deck'][-1]))
    elif op == 'remove_card':
        _pop_card(updated, _card_token(old_start['deck'][args['index']]), REMOVE_ORDER)
    elif op == 'set_card':
        before = _card_token(old_start['deck'][args['index']])
        after = _card_token(new_start['deck'][args['index']])
        if before['upgraded'] != after['upgraded']:
            for pile in UPGRADE_ORDER:
                for card in updated[pile]:
                    if card['id'] == before['id'] and bool(card['upgraded']) == before['upgraded']:
                        card['upgraded'] = after['upgraded']
                        break
                else:
                    continue
                break
    elif op == 'set_bottled' and args.get('bottled') and len(updated['hand']) < MAX_HAND_SIZE:
        moved = _pop_card(updated, _card_token(new_start['deck'][args['index']]), ('draw', 'discard', 'exhaust'))
        if moved is not None:
            updated['hand'].append(moved)
    elif op in ('add_relic', 'remove_relic', 'set_relic_data') and old_valid and new_valid:
        before = turns.build(old_start)['turn']
        after = turns.build(new_start)['turn']
        for stat in ('energy', 'block'):
            delta = after['player'][stat] - before['player'][stat]
            if delta:
                updated['player'][stat] = max(0, updated['player'][stat] + delta)
        _apply_status_delta(before['player']['statuses'], after['player']['statuses'], updated['player']['statuses'])
        if len(before['monsters']) == len(after['monsters']) == len(updated['monsters']):
            for bm, am, um in zip(before['monsters'], after['monsters'], updated['monsters']):
                _apply_status_delta(bm['statuses'], am['statuses'], um['statuses'])

    if new_valid:
        try:
            updated = turns.build(new_start, updated)['turn']
        except ValueError:
            updated['monsters'] = turns.build(new_start)['turn']['monsters']
            updated = turns.build(new_start, updated)['turn']
    return updated
