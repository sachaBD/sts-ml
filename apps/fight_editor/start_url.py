"""A fight row as a readable URL query, e.g. encounter=JAW_WORM&hp=60&deck=STRIKE_RED*5,BASH+&relics=PEN_NIB:3.

Lossless for every start without problems(). Fields a query leaves out are taken from a base row, so a hand-written
link needs only the values it changes."""
import copy
from urllib.parse import quote, unquote

from sts_lightspeed.enums import CARDS, ENCOUNTERS, POTIONS, RELICS

from environments.combat.start_edits import ROOMS
from environments.combat.starts import rng_state

NUMBERS = ('act', 'floor', 'ascension', 'burning_elite_buff', 'hp', 'max_hp', 'gold', 'seed')
NAMED = {'encounter': ENCOUNTERS, 'cur_room': ROOMS, 'last_room': ROOMS}
RNGS = ('misc_rng', 'potion_rng')
EMPTY = '-'  # an empty potion slot


def card_token(card):
    return CARDS[card['id']] + '+' * card['upgraded'] + (f":{card['misc']}" if card['misc'] else '')


def card(token):
    name, _, misc = token.partition(':')
    upgraded = name.endswith('+')
    return dict(id=CARDS.index(name.removesuffix('+')), upgraded=upgraded, misc=int(misc or 0))


def runs(tokens):
    """Consecutive equal tokens as TOKEN*n."""
    out = []
    for token in tokens:
        if out and out[-1][0] == token:
            out[-1][1] += 1
        else:
            out.append([token, 1])
    return ','.join(token if n == 1 else f'{token}*{n}' for token, n in out)


def unruns(text):
    tokens = []
    for item in filter(None, text.split(',')):
        token, _, n = item.partition('*')
        tokens += [token] * int(n or 1)
    return tokens


def to_query(row):
    s = row['state']
    if s.get('turn') is not None:
        return None
    fields = {k: NAMED[k][s[k]] for k in NAMED} | {k: str(s[k]) for k in NUMBERS}
    fields |= {k: f"{s[k]['counter']}.{s[k]['seed0']}.{s[k]['seed1']}" for k in RNGS if s[k] != rng_state(s['seed'])}
    fields['potions'] = ','.join(EMPTY if p == POTIONS.index('EMPTY_POTION_SLOT') else POTIONS[p] for p in s['potions'])
    fields['relics'] = ','.join(RELICS[r['id']] + (f":{r['data']}" if r['data'] else '') for r in s['relics'])
    fields['deck'] = runs(card_token(c) for c in s['draw'])
    if s['bottled'] != [-1, -1, -1]:
        fields['bottled'] = ','.join(map(str, s['bottled']))
    fields['fight_id'] = row['fight_id']
    return '&'.join(f'{k}={quote(v, safe=",:*+.-_")}' for k, v in fields.items())


def from_query(query, base):
    """The row query describes, with base's values where the query has none."""
    fields = dict(item.split('=', 1) for item in query.split('&') if item)
    fields = {k: unquote(v) for k, v in fields.items()}
    row = copy.deepcopy(base)
    s = row['state']
    row['fight_id'] = fields.pop('fight_id', row['fight_id'])
    for k in NUMBERS:
        if k in fields:
            s[k] = int(fields.pop(k))
    for k, names in NAMED.items():
        if k in fields:
            s[k] = names.index(fields.pop(k))
    for k in RNGS:
        counter, seed0, seed1 = fields.pop(k).split('.') if k in fields else (None, None, None)
        s[k] = dict(counter=int(counter), seed0=int(seed0), seed1=int(seed1)) if counter else rng_state(s['seed'])
    if 'potions' in fields:
        s['potions'] = [POTIONS.index('EMPTY_POTION_SLOT' if p == EMPTY else p) for p in fields.pop('potions').split(',') if p]
        s['potion_capacity'] = len(s['potions'])
    if 'relics' in fields:
        s['relics'] = [dict(id=RELICS.index(name), data=int(data or 0))
                       for name, _, data in (r.partition(':') for r in fields.pop('relics').split(',') if r)]
    if 'deck' in fields:
        s['draw'] = [card(token) for token in unruns(fields.pop('deck'))]
        s['bottled'] = [-1, -1, -1]
    if 'bottled' in fields:
        s['bottled'] = [int(b) for b in fields.pop('bottled').split(',')]
    if fields:
        raise ValueError(f'unknown fields: {sorted(fields)}')
    return row
