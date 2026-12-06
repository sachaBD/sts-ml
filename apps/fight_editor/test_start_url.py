"""A pre-combat CombatState's URL query brings back exactly that fight, whatever base its missing fields come from."""
import random
import unittest

from sts_lightspeed.enums import CARDS, ENCOUNTERS, POTIONS, RELICS

from environments.combat.state_edits import edit, problems

from .document import Document
from .start_url import from_query, to_query


def varied(rng, row):
    s = row['state']
    s = edit(s, 'reseed', seed=rng.getrandbits(64))
    s['misc_rng']['counter'] = rng.choice([0, 66])
    s = edit(s, 'set_field', field='encounter', value=rng.randrange(1, len(ENCOUNTERS)))
    for _ in range(rng.randrange(30)):
        s = edit(s, 'add_card', id=rng.randrange(1, len(CARDS)), upgraded=rng.random() < .5, misc=rng.choice([0, 0, 7]))
    held = {r['id'] for r in s['player']['relics']}
    for relic in rng.sample([r for r in range(len(RELICS)) if r not in held], rng.randrange(5)):
        s = edit(s, 'add_relic', id=relic, data=rng.choice([0, 3]))
    s = edit(s, 'set_potion_capacity', capacity=rng.randrange(6))
    for slot in range(s['player']['potion_capacity']):
        s = edit(s, 'set_potion', slot=slot, id=rng.randrange(1, len(POTIONS)))
    for index in rng.sample(range(len(s['cards']['draw'])), min(len(s['cards']['draw']), rng.randrange(4))):
        s = edit(s, 'set_bottled', index=index, bottled=True)
    return dict(row, fight_id=f'x:{rng.random()}&y=1', state=s)


class Lossless(unittest.TestCase):
    def test_query_round_trips_any_buildable_precombat_state(self):
        rng, doc = random.Random(0), Document()
        for _ in range(300):
            row = varied(rng, doc.starter())
            self.assertEqual(problems(row['state']), [])
            self.assertEqual(from_query(to_query(row), varied(rng, doc.starter())), row)


if __name__ == '__main__':
    unittest.main()
