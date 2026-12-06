"""Edits to a CombatState (combat_state.hpp), keeping invariants: bottled cards follow their draw-pile index and potion
slots match potion capacity."""
import copy

from sts_lightspeed.enums import CARDS, ENCOUNTERS, POTIONS, RELICS

from .starts import EMPTY_POTION_SLOT, rng_state

# lightspeed's sts::Room, by value.
ROOMS = ('SHOP', 'REST', 'EVENT', 'ELITE', 'MONSTER', 'TREASURE', 'BOSS', 'BOSS_TREASURE', 'NONE', 'INVALID')
PILES = ('hand', 'draw', 'discard', 'exhaust')
MAX_POTION_SLOTS = 5  # GameContext::potions
MAX_HAND_SIZE = 10    # CardManager::MAX_HAND_SIZE
SCALARS = ('ascension', 'act', 'floor', 'encounter', 'cur_room', 'last_room', 'burning_elite_buff', 'hp', 'max_hp', 'gold')


def set_field(start, field, value):
    if field not in SCALARS:
        raise ValueError(f'not an editable field: {field}')
    start[field] = int(value)


def reseed(start, seed):
    """The seed and both game RNGs as the simulator seeds them."""
    seed = int(seed)
    start.update(seed=seed, misc_rng=rng_state(seed), potion_rng=rng_state(seed))


def add_card(state, id, upgraded=False, misc=0, pile='draw'):
    if pile not in PILES:
        raise ValueError(f'unknown pile: {pile}')
    state.setdefault(pile, []).append(dict(id=int(id), upgraded=bool(upgraded), misc=int(misc)))


def remove_card(state, index, pile='draw'):
    if pile not in PILES:
        raise ValueError(f'unknown pile: {pile}')
    del state[pile][index]
    if pile == 'draw' and state.get('turn') is None:
        state['bottled'] = [-1 if b == index else b - (b > index) for b in state['bottled']]


def set_card(state, index, upgraded, misc=0, pile='draw'):
    if pile not in PILES:
        raise ValueError(f'unknown pile: {pile}')
    state[pile][index].update(upgraded=bool(upgraded), misc=int(misc))


def set_bottled(state, index, bottled):
    """Bottle the card into a free slot, or unbottle it."""
    if state.get('turn') is not None:
        raise ValueError('bottled slots only apply before combat starts')
    slots = state['bottled']
    if not bottled:
        state['bottled'] = [-1 if b == index else b for b in slots]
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


def to_precombat(state):
    """Collapse a live CombatState back to pre-combat (all cards in draw, live turn fields removed)."""
    if state.get('turn') is None:
        return
    state['draw'] = [c for pile in PILES for c in state.get(pile, ())]
    state['bottled'] = [-1, -1, -1]
    for key in ('turn', 'monsters', 'hand', 'discard', 'exhaust', 'block', 'energy', 'statuses'):
        state.pop(key, None)


EDITS = {f.__name__: f for f in (set_field, reseed, add_card, remove_card, set_card, set_bottled, add_relic,
                                 remove_relic, set_relic_data, set_potion, set_potion_capacity, to_precombat)}


def edit(state, op, **args):
    """A copy of state with the named edit applied."""
    edited = copy.deepcopy(state)
    EDITS[op](edited, **args)
    return edited


def problems(state):
    """What would stop load_battle from building this state, or make it a fight the game cannot reach."""
    found = []
    if not 1 <= state['hp'] <= state['max_hp']:
        found.append('hp must be in [1, max_hp]')
    if not 0 < state['encounter'] < len(ENCOUNTERS):
        found.append('unknown encounter')
    if len(state['potions']) != state['potion_capacity']:
        found.append('potion slots differ from potion capacity')
    if any(not 0 < p < len(POTIONS) for p in state['potions']):
        found.append('unknown potion')
    live = state.get('turn') is not None
    if live != (state.get('monsters') is not None):
        found.append('turn and monsters must both be null (pre-combat) or both set (live turn)')
    piles = PILES if live else ('draw',)
    if any(not 0 < c['id'] < len(CARDS) for pile in piles for c in state.get(pile, ())):
        found.append('unknown card')
    if len(state.get('hand', ())) > MAX_HAND_SIZE:
        found.append(f'at most {MAX_HAND_SIZE} cards in hand')
    if any(not 0 <= r['id'] < len(RELICS) for r in state['relics']):
        found.append('unknown relic')
    if len({r['id'] for r in state['relics']}) != len(state['relics']):
        found.append('duplicate relic')
    if not live:
        bottled = [b for b in state['bottled'] if b != -1]
        if len(state['bottled']) != 3 or len(set(bottled)) != len(bottled) or any(not 0 <= b < len(state['draw']) for b in bottled):
            found.append('bottled must be 3 distinct deck indices or -1')
    elif not isinstance(state['monsters'], list) or not state['monsters']:
        found.append('live turn needs monsters')
    return found
