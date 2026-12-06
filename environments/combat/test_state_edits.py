"""Invariants for unified CombatState edits and validation."""
import random
import unittest

from sts_lightspeed.enums import CARDS, ENCOUNTERS, POTIONS, RELICS

from .starts import EMPTY_POTION_SLOT, rng_state
from .state_edits import MAX_POTION_SLOTS, ROOMS, edit, problems


def precombat(deck_size=6):
    return dict(
        encounter=ENCOUNTERS.index('JAW_WORM'), ascension=20, act=1, floor=1,
        cur_room=ROOMS.index('MONSTER'), last_room=ROOMS.index('NONE'), burning_elite_buff=-1,
        seed=1, misc_rng=rng_state(1), potion_rng=rng_state(1),
        player=dict(hp=50, max_hp=80, gold=99, block=0, energy=3, statuses={},
                    relics=[dict(id=RELICS.index('BURNING_BLOOD'), data=0)],
                    potions=[EMPTY_POTION_SLOT] * 2, potion_capacity=2),
        cards=dict(hand=[], draw=[dict(id=CARDS.index('STRIKE_RED'), upgraded=False, misc=tag) for tag in range(deck_size)],
                   discard=[], exhaust=[], bottled=[-1, -1, -1]),
        turn=None, monsters=None,
    )


class StateEditInvariants(unittest.TestCase):
    def test_bottled_indices_follow_cards_across_random_precombat_edits(self):
        rng = random.Random(0)
        state = precombat(8)
        expected = set()
        for _ in range(80):
            draw = state['cards']['draw']
            action = rng.choice(('add', 'remove', 'bottle', 'unbottle'))
            if action == 'add':
                state = edit(state, 'add_card', id=CARDS.index('BASH'), misc=rng.randrange(100, 999))
            elif action == 'remove' and draw:
                index = rng.randrange(len(draw))
                expected.discard(draw[index]['misc'])
                state = edit(state, 'remove_card', index=index)
            elif action == 'bottle' and draw and -1 in state['cards']['bottled']:
                index = rng.randrange(len(draw))
                expected.add(draw[index]['misc'])
                state = edit(state, 'set_bottled', index=index, bottled=True)
            elif action == 'unbottle' and draw:
                index = rng.randrange(len(draw))
                expected.discard(draw[index]['misc'])
                state = edit(state, 'set_bottled', index=index, bottled=False)
            self.assertEqual(problems(state), [])
            actual = {state['cards']['draw'][b]['misc'] for b in state['cards']['bottled'] if b != -1}
            self.assertEqual(actual, expected)

    def test_to_precombat_collapses_all_piles_and_clears_turn_and_monsters(self):
        state = precombat(3)
        state['turn'] = 2
        state['monsters'] = [dict(hp=40, max_hp=40, block=0, intent='JAW_WORM_CHOMP', statuses={})]
        state['player'].update(block=12, statuses={'STRENGTH': 2})
        state['cards']['hand'] = [state['cards']['draw'].pop(0)]
        state['cards']['discard'] = [state['cards']['draw'].pop(0)]
        self.assertEqual(problems(state), [])

        collapsed = edit(state, 'to_precombat')
        self.assertEqual(problems(collapsed), [])
        self.assertIsNone(collapsed['turn'])
        self.assertIsNone(collapsed['monsters'])
        self.assertEqual(len(collapsed['cards']['draw']), 3)
        self.assertEqual(collapsed['cards']['hand'], [])
        self.assertEqual(collapsed['player']['block'], 0)
        self.assertEqual(collapsed['player']['statuses'], {})

    def test_potion_capacity_and_half_initialized_validation(self):
        state = precombat()
        for cap in range(MAX_POTION_SLOTS + 1):
            changed = edit(state, 'set_potion_capacity', capacity=cap)
            self.assertEqual(len(changed['player']['potions']), cap)
            self.assertEqual(problems(changed), [])
        bad = edit(state, 'set_field', field='hp', value=0)
        self.assertTrue(problems(bad))
        half = dict(state, turn=0)
        self.assertTrue(problems(half))


if __name__ == '__main__':
    unittest.main()
