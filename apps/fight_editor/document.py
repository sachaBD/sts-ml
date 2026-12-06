"""A fights file (JSONL rows of {fight_id, start}) open for editing; rows keep any other fields they carry."""
import copy
import hashlib
import json
import os
from pathlib import Path
from uuid import uuid4

from sts_lightspeed.enums import CARDS, ENCOUNTERS, RELICS

from environments.combat.start_edits import ROOMS, edit, problems
from environments.combat.starts import EMPTY_POTION_SLOT

STARTER_DECK = ['STRIKE_RED'] * 5 + ['DEFEND_RED'] * 4 + ['BASH', 'ASCENDERS_BANE']
STARTER = dict(
    ascension=20, act=1, floor=1, encounter=ENCOUNTERS.index('JAW_WORM'), cur_room=ROOMS.index('MONSTER'),
    last_room=ROOMS.index('NONE'), burning_elite_buff=-1, gold=99, hp=75, max_hp=75, potion_capacity=2,
    potions=[EMPTY_POTION_SLOT] * 2, relics=[dict(id=RELICS.index('BURNING_BLOOD'), data=0)],
    deck=[dict(id=CARDS.index(c), upgraded=False, misc=0) for c in STARTER_DECK], bottled=[-1, -1, -1])


class Document:
    def __init__(self, rows=(), path=None):
        self.rows, self.path, self.dirty = list(rows), path, False

    @classmethod
    def open(cls, path):
        rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
        if missing := [i for i, row in enumerate(rows) if not {'fight_id', 'start'} <= row.keys()]:
            raise ValueError(f'rows without fight_id and start: {missing[:5]}')
        return cls(rows, Path(path))

    def save(self, path, overwrite=False):
        """Write every row, only if every start is buildable; replace an existing file only when asked."""
        path = Path(path)
        if bad := {row['fight_id']: p for row in self.rows if (p := problems(row['start']))}:
            raise ValueError(f'not saved, starts with problems: {bad}')
        if path.exists() and not overwrite:
            raise FileExistsError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + '.partial')
        partial.write_text(''.join(json.dumps(row) + '\n' for row in self.rows))
        os.replace(partial, path)
        self.path, self.dirty = path, False

    def edit(self, fight, op, **args):
        self.rows[fight]['start'] = edit(self.rows[fight]['start'], op, **args)
        self.dirty = True

    def set_turn(self, fight, turn):
        """Keep turn (environments/combat/turn_state.hpp) with the fight, under 'turn'."""
        self.rows[fight]['turn'] = turn
        self.dirty = True

    def clear_turn(self, fight):
        if self.rows[fight].pop('turn', None) is not None:
            self.dirty = True

    def starter(self):
        """A freshly seeded Ironclad starter fight, not yet in the document."""
        fight_id = self.fresh_id()
        seed = int.from_bytes(hashlib.sha256(fight_id.encode()).digest()[:8], 'little')
        return dict(fight_id=fight_id, start=edit(STARTER, 'reseed', seed=seed))

    def add(self):
        self.rows.append(self.starter())
        self.dirty = True

    def adopt(self, row):
        """The index of the fight with row's fight_id and start, adding row (renamed if its fight_id is taken)."""
        for i, r in enumerate(self.rows):
            if (r['fight_id'], r['start']) == (row['fight_id'], row['start']):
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
