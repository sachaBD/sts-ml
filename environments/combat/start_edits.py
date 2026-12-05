"""Edits to a fight start (fight_start.hpp), each returning a new start that keeps the start's own invariants:
bottled cards follow their deck index and potion slots match potion capacity."""
import copy

from sts_lightspeed.enums import CARDS, ENCOUNTERS, POTIONS, RELICS

from .starts import EMPTY_POTION_SLOT, rng_state

# lightspeed's sts::Room, by value.
ROOMS = ('SHOP', 'REST', 'EVENT', 'ELITE', 'MONSTER', 'TREASURE', 'BOSS', 'BOSS_TREASURE', 'NONE', 'INVALID')
MAX_POTION_SLOTS = 5  # GameContext::potions
SCALARS = ('ascension', 'act', 'floor', 'encounter', 'cur_room', 'last_room', 'burning_elite_buff', 'hp', 'max_hp', 'gold')


def set_field(start, field, value):
    if field not in SCALARS:
        raise ValueError(f'not an editable field: {field}')
    start[field] = int(value)


def reseed(start, seed):
    """The seed and both game RNGs as the simulator seeds them."""
    seed = int(seed)
    start.update(seed=seed, misc_rng=rng_state(seed), potion_rng=rng_state(seed))


def add_card(start, id, upgraded=False, misc=0):
    start['deck'].append(dict(id=int(id), upgraded=bool(upgraded), misc=int(misc)))


def remove_card(start, index):
    del start['deck'][index]
    start['bottled'] = [-1 if b == index else b - (b > index) for b in start['bottled']]


def set_card(start, index, upgraded, misc):
    start['deck'][index].update(upgraded=bool(upgraded), misc=int(misc))


def set_bottled(start, index, bottled):
    """Bottle the card into a free slot, or unbottle it."""
    slots = start['bottled']
    if not bottled:
        start['bottled'] = [-1 if b == index else b for b in slots]
    elif index not in slots:
        if -1 not in slots:
            raise ValueError('every bottle slot is full')
        slots[slots.index(-1)] = index


def add_relic(start, id, data=0):
    start['relics'].append(dict(id=int(id), data=int(data)))


def remove_relic(start, index):
    del start['relics'][index]


def set_relic_data(start, index, data):
    start['relics'][index]['data'] = int(data)


def set_potion(start, slot, id):
    start['potions'][slot] = int(id)


def set_potion_capacity(start, capacity):
    """Slots beyond the new capacity are dropped; new slots are empty."""
    if not 0 <= capacity <= MAX_POTION_SLOTS:
        raise ValueError(f'potion capacity must be in [0, {MAX_POTION_SLOTS}]')
    start['potion_capacity'] = capacity
    start['potions'] = (start['potions'] + [EMPTY_POTION_SLOT] * capacity)[:capacity]


EDITS = {f.__name__: f for f in (set_field, reseed, add_card, remove_card, set_card, set_bottled, add_relic,
                                 remove_relic, set_relic_data, set_potion, set_potion_capacity)}


def edit(start, op, **args):
    """A copy of start with the named edit applied."""
    edited = copy.deepcopy(start)
    EDITS[op](edited, **args)
    return edited


def problems(start):
    """What would stop start_battle from building this start, or make it a fight the game cannot reach."""
    found = []
    if not 1 <= start['hp'] <= start['max_hp']:
        found.append('hp must be in [1, max_hp]')
    if not 0 < start['encounter'] < len(ENCOUNTERS):
        found.append('unknown encounter')
    if len(start['potions']) != start['potion_capacity']:
        found.append('potion slots differ from potion capacity')
    if any(not 0 < p < len(POTIONS) for p in start['potions']):
        found.append('unknown potion')
    if any(not 0 < c['id'] < len(CARDS) for c in start['deck']):
        found.append('unknown card')
    if any(not 0 <= r['id'] < len(RELICS) for r in start['relics']):
        found.append('unknown relic')
    if len({r['id'] for r in start['relics']}) != len(start['relics']):
        found.append('duplicate relic')
    bottled = [b for b in start['bottled'] if b != -1]
    if len(start['bottled']) != 3 or len(set(bottled)) != len(bottled) or any(not 0 <= b < len(start['deck']) for b in bottled):
        found.append('bottled must be 3 distinct deck indices or -1')
    return found
