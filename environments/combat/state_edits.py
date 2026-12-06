"""Edits and invariants for a unified CombatState (environments/combat/combat_state.hpp)."""
import copy

from sts_lightspeed.enums import CARDS, ENCOUNTERS, POTIONS, RELICS

from .starts import EMPTY_POTION_SLOT, rng_state

# lightspeed's sts::Room, by value.
ROOMS = ('SHOP', 'REST', 'EVENT', 'ELITE', 'MONSTER', 'TREASURE', 'BOSS', 'BOSS_TREASURE', 'NONE', 'INVALID')
PILES = ('hand', 'draw', 'discard', 'exhaust')
MAX_POTION_SLOTS = 5  # GameContext::potions
MAX_HAND_SIZE = 10    # CardManager::MAX_HAND_SIZE
SCALARS = ('ascension', 'act', 'floor', 'encounter', 'cur_room', 'last_room', 'burning_elite_buff')
PLAYER_SCALARS = ('hp', 'max_hp', 'gold', 'block', 'energy')


def set_field(state, field, value):
    if field in SCALARS:
        state[field] = int(value)
    elif field in PLAYER_SCALARS:
        state['player'][field] = int(value)
    else:
        raise ValueError(f'not an editable field: {field}')


def reseed(state, seed):
    """The seed and both game RNGs as the simulator seeds them."""
    seed = int(seed)
    state.update(seed=seed, misc_rng=rng_state(seed), potion_rng=rng_state(seed))


def add_card(state, id, upgraded=False, misc=0, pile='draw', top=False):
    if pile not in PILES:
        raise ValueError(f'unknown pile: {pile}')
    card = dict(id=int(id), upgraded=bool(upgraded), misc=int(misc))
    if top:
        state['cards'][pile].insert(0, card)
    else:
        state['cards'][pile].append(card)


def remove_card(state, index, pile='draw'):
    if pile not in PILES:
        raise ValueError(f'unknown pile: {pile}')
    del state['cards'][pile][index]
    if pile == 'draw' and state['turn'] is None:
        state['cards']['bottled'] = [-1 if b == index else b - (b > index) for b in state['cards']['bottled']]


def set_card(state, index, upgraded, misc=0, pile='draw'):
    if pile not in PILES:
        raise ValueError(f'unknown pile: {pile}')
    state['cards'][pile][index].update(upgraded=bool(upgraded), misc=int(misc))


def set_bottled(state, index, bottled):
    """Bottle a pre-combat draw-pile card into a free slot, or unbottle it."""
    if state['turn'] is not None:
        raise ValueError('bottled slots only apply before combat starts')
    slots = state['cards']['bottled']
    if not bottled:
        state['cards']['bottled'] = [-1 if b == index else b for b in slots]
    elif index not in slots:
        if -1 not in slots:
            raise ValueError('every bottle slot is full')
        slots[slots.index(-1)] = index


def add_relic(state, id, data=0):
    state['player']['relics'].append(dict(id=int(id), data=int(data)))


def remove_relic(state, index):
    del state['player']['relics'][index]


def set_relic_data(state, index, data):
    state['player']['relics'][index]['data'] = int(data)


def set_potion(state, slot, id):
    state['player']['potions'][slot] = int(id)


def set_potion_capacity(state, capacity):
    """Slots beyond the new capacity are dropped; new slots are empty."""
    if not 0 <= capacity <= MAX_POTION_SLOTS:
        raise ValueError(f'potion capacity must be in [0, {MAX_POTION_SLOTS}]')
    player = state['player']
    player['potion_capacity'] = capacity
    player['potions'] = (player['potions'] + [EMPTY_POTION_SLOT] * capacity)[:capacity]


def to_precombat(state):
    """Collapse a live CombatState back to pre-combat (all cards in draw, turn and monsters null)."""
    cards = state['cards']
    if state['turn'] is not None:
        cards['draw'] = cards['hand'] + cards['draw'] + cards['discard'] + cards['exhaust']
        cards['hand'], cards['discard'], cards['exhaust'] = [], [], []
        cards['bottled'] = [-1, -1, -1]
        state['player']['block'] = 0
        state['player']['statuses'] = {}
        state['turn'] = None
        state['monsters'] = None


EDITS = {f.__name__: f for f in (
    set_field, reseed, add_card, remove_card, set_card, set_bottled,
    add_relic, remove_relic, set_relic_data, set_potion, set_potion_capacity, to_precombat,
)}


def edit(state, op, **args):
    """A copy of state with the named edit applied."""
    edited = copy.deepcopy(state)
    EDITS[op](edited, **args)
    return edited


def problems(state):
    """What would stop load_battle from building this state, or make it unreachable."""
    found = []
    player = state['player']
    cards = state['cards']
    if not 1 <= player['hp'] <= player['max_hp']:
        found.append('hp must be in [1, max_hp]')
    if not 0 < state['encounter'] < len(ENCOUNTERS):
        found.append('unknown encounter')
    if len(player['potions']) != player['potion_capacity']:
        found.append('potion slots differ from potion capacity')
    if any(not 0 < p < len(POTIONS) for p in player['potions']):
        found.append('unknown potion')
    if any(not 0 < c['id'] < len(CARDS) for pile in PILES for c in cards[pile]):
        found.append('unknown card')
    if len(cards['hand']) > MAX_HAND_SIZE:
        found.append(f'at most {MAX_HAND_SIZE} cards in hand')
    if any(not 0 <= r['id'] < len(RELICS) for r in player['relics']):
        found.append('unknown relic')
    if len({r['id'] for r in player['relics']}) != len(player['relics']):
        found.append('duplicate relic')
    live = state['turn'] is not None
    if live != (state['monsters'] is not None):
        found.append('turn and monsters must both be null (pre-combat) or both set (live turn)')
    if not live:
        if any(cards[p] for p in ('hand', 'discard', 'exhaust')):
            found.append('pre-combat state cannot have cards in hand, discard, or exhaust')
        bottled = [b for b in cards['bottled'] if b != -1]
        if (len(cards['bottled']) != 3 or len(set(bottled)) != len(bottled)
                or any(not 0 <= b < len(cards['draw']) for b in bottled)):
            found.append('bottled must be 3 distinct deck indices or -1')
    else:
        if not 0 <= state['turn'] <= 999:
            found.append('turn must be in [0, 999]')
        if not isinstance(state['monsters'], list) or not state['monsters']:
            found.append('live turn needs monsters')
    return found
