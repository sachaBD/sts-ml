"""Invariants of start edits, for any sequence of edits."""
import random
import unittest

from sts_lightspeed.enums import CARDS, POTIONS

from .start_edits import MAX_POTION_SLOTS, edit, problems
from .starts import EMPTY_POTION_SLOT, rng_state


def start(deck_size):
    # misc tags each card so a test can tell cards apart.
    return dict(ascension=20, act=1, floor=1, encounter=2, cur_room=4, last_room=8, burning_elite_buff=-1, gold=0,
                hp=50, max_hp=80, seed=1, misc_rng=rng_state(1), potion_rng=rng_state(1), potion_capacity=2,
                potions=[EMPTY_POTION_SLOT] * 2, relics=[], bottled=[-1, -1, -1],
                draw=[dict(id=CARDS.index('STRIKE_RED'), upgraded=False, misc=tag) for tag in range(deck_size)])


def bottled_tags(s):
    return {s['draw'][b]['misc'] for b in s['bottled'] if b != -1}


class EditInvariants(unittest.TestCase):
    def test_bottles_follow_their_cards_through_removals(self):
        rng = random.Random(0)
        for _ in range(200):
            s = start(rng.randint(3, 12))
            for index in rng.sample(range(len(s['draw'])), 3):
                s = edit(s, 'set_bottled', index=index, bottled=True)
            expected = bottled_tags(s)
            while s['draw']:
                index = rng.randrange(len(s['draw']))
                expected.discard(s['draw'][index]['misc'])
                s = edit(s, 'remove_card', index=index)
                self.assertEqual(bottled_tags(s), expected)
                self.assertEqual(problems(s), [])

    def test_potion_slots_match_capacity_and_keep_their_potions(self):
        rng = random.Random(0)
        s = start(1)
        for _ in range(200):
            before = s['potions']
            s = edit(s, 'set_potion_capacity', capacity=rng.randint(0, MAX_POTION_SLOTS))
            kept = min(len(before), s['potion_capacity'])
            self.assertEqual(s['potions'][:kept], before[:kept])
            self.assertEqual(problems(s), [])
            if s['potions']:
                s = edit(s, 'set_potion', slot=rng.randrange(len(s['potions'])), id=rng.randrange(1, len(POTIONS)))

    def test_to_precombat_collapses_live_piles_and_drops_turn_fields(self):
        s = start(3)
        s.update(turn=2, block=9, energy=4, statuses={'STRENGTH': 2},
                 hand=[s['draw'].pop(0)], discard=[s['draw'].pop(0)], exhaust=[],
                 monsters=[dict(hp=40, max_hp=40, block=0, intent='JAW_WORM_CHOMP', statuses={})])
        self.assertEqual(problems(s), [])
        collapsed = edit(s, 'to_precombat')
        self.assertEqual(problems(collapsed), [])
        self.assertNotIn('turn', collapsed)
        self.assertEqual(len(collapsed['draw']), 3)


if __name__ == '__main__':
    unittest.main()
