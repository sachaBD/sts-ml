"""A fights file (JSONL rows of {fight_id, state}) open for editing; rows keep any other fields they carry."""
import copy
import hashlib
import json
import os
from pathlib import Path
from uuid import uuid4

from sts_lightspeed.enums import CARDS, ENCOUNTERS, RELICS

from environments.combat.starts import EMPTY_POTION_SLOT, rng_state
from environments.combat.state_edits import ROOMS, edit, problems

STARTER_DECK = ['STRIKE_RED'] * 5 + ['DEFEND_RED'] * 4 + ['BASH', 'ASCENDERS_BANE']
STARTER = dict(
    encounter=ENCOUNTERS.index('JAW_WORM'), ascension=20, act=1, floor=1,
    cur_room=ROOMS.index('MONSTER'), last_room=ROOMS.index('NONE'), burning_elite_buff=-1,
    player=dict(hp=75, max_hp=75, gold=99, block=0, energy=3, statuses={},
                relics=[dict(id=RELICS.index('BURNING_BLOOD'), data=0)],
                potions=[EMPTY_POTION_SLOT] * 2, potion_capacity=2),
    cards=dict(hand=[], draw=[dict(id=CARDS.index(c), upgraded=False, misc=0) for c in STARTER_DECK],
               discard=[], exhaust=[], bottled=[-1, -1, -1]),
    turn=None, monsters=None,
)


def seeded_state(base_state, fight_id):
    """A copy of base_state named fight_id, with a fresh seed derived from that name."""
    seed = int.from_bytes(hashlib.sha256(fight_id.encode()).digest()[:8], 'little')
    state = copy.deepcopy(base_state)
    state.update(seed=seed, misc_rng=rng_state(seed), potion_rng=rng_state(seed))
    return dict(fight_id=fight_id, state=state)


class Document:
    def __init__(self, rows=(), path=None):
        self.rows, self.path, self.dirty = list(rows), path, False

    @classmethod
    def open(cls, path):
        rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
        if missing := [i for i, row in enumerate(rows) if not {'fight_id', 'state'} <= row.keys()]:
            raise ValueError(f'rows without fight_id and state: {missing[:5]}')
        return cls(rows, Path(path))

    def save(self, path, overwrite=False):
        """Write every row, only if every state is buildable; replace an existing file only when asked."""
        path = Path(path)
        if bad := {row['fight_id']: p for row in self.rows if (p := problems(row['state']))}:
            raise ValueError(f'not saved, states with problems: {bad}')
        if path.exists() and not overwrite:
            raise FileExistsError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + '.partial')
        partial.write_text(''.join(json.dumps(row) + '\n' for row in self.rows))
        os.replace(partial, path)
        self.path, self.dirty = path, False

    def edit(self, fight, op, **args):
        self.rows[fight]['state'] = edit(self.rows[fight]['state'], op, **args)
        self.dirty = True

    def set_state(self, fight, state):
        self.rows[fight]['state'] = state
        self.dirty = True

    def reset_turn(self, fight):
        if self.rows[fight]['state']['turn'] is not None:
            self.edit(fight, 'to_precombat')

    def starter(self):
        """A freshly seeded Ironclad starter fight, not yet in the document."""
        return seeded_state(STARTER, self.fresh_id())

    def add(self):
        self.rows.append(self.starter())
        self.dirty = True

    def adopt(self, row):
        """The index of the fight with row's fight_id and state, adding row (renamed if its fight_id is taken)."""
        for i, r in enumerate(self.rows):
            if (r['fight_id'], r['state']) == (row['fight_id'], row['state']):
                return i
        if any(r['fight_id'] == row['fight_id'] for r in self.rows):
            row = dict(row, fight_id=self.fresh_id())
        self.rows.append(row)
        self.dirty = True
        return len(self.rows) - 1

    def duplicate(self, fight):
        row = copy.deepcopy(self.rows[fight])
        row['fight_id'] = self.fresh_id()
        self.rows.insert(fight + 1, row)
        self.dirty = True

    def delete(self, fight):
        del self.rows[fight]
        self.dirty = True

    def rename(self, fight, fight_id):
        if any(row['fight_id'] == fight_id for row in self.rows):
            raise ValueError(f'fight_id already used: {fight_id}')
        self.rows[fight]['fight_id'] = fight_id
        self.dirty = True

    def fresh_id(self):
        return f'edited:{uuid4().hex[:12]}'
