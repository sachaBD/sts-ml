"""Invariants of CombatStates drawn from a pool, for any pool, name and variation."""
from collections import Counter
import unittest

from sts_lightspeed.enums import CARDS, ENCOUNTERS, POTIONS

from .starts import EMPTY_POTION_SLOT, POTION_BELT, Starts

PURITY = dict(id=CARDS.index('PURITY'), upgraded=False, misc=0)
POOL = [dict(fight_id=name, state=dict(hp=hp, max_hp=80, seed=0, ascension=20, relics=relics, potion_capacity=2,
                                       potions=[EMPTY_POTION_SLOT] * 2, draw=deck))
        for name, hp, relics, deck in (('low', 2, [], []), ('mid', 40, [], [PURITY]),
                                       ('full', 80, [dict(id=POTION_BELT, data=0)], []))]
DECKS = {d['fight_id']: d['state'] for d in POOL}
SEEDS = {'seed', 'misc_rng', 'potion_rng'}
VARIED = SEEDS | {'hp', 'potion_capacity', 'potions'}


def deck(fight):
    return DECKS[fight['fight_id'].split(':')[-2]]


class DrawInvariants(unittest.TestCase):
    def test_fights_are_freshly_seeded_pool_decks(self):
        fights = Starts(hp_jitter=0.1, potions=True).draw(POOL, 'ns:1', 300)
        self.assertEqual(len(fights), 300)
        self.assertEqual(len({f['fight_id'] for f in fights}), len(fights))
        self.assertEqual(len({f['state']['seed'] for f in fights}), len(fights))
        stable = lambda state: {k: v for k, v in state.items() if k not in VARIED}
        for f in fights:
            self.assertEqual(stable(f['state']), stable(deck(f)))

    def test_a_name_always_draws_the_same_fights(self):
        self.assertEqual(Starts(hp_jitter=0.1).draw(POOL, 'ns:1', 50), Starts(hp_jitter=0.1).draw(POOL, 'ns:1', 50))

    def test_hp_stays_playable(self):
        for hp_jitter in (0, 0.1, 2):
            for f in Starts(hp_jitter).draw(POOL, 'ns:1', 300):
                self.assertTrue(1 <= f['state']['hp'] <= f['state']['max_hp'])
                if not hp_jitter:
                    self.assertEqual(f['state']['hp'], deck(f)['hp'])

    def test_excluded_potions_are_never_drawn(self):
        excluded = ('ELIXIR_POTION', 'GAMBLERS_BREW')
        for f in Starts(potions=True, excluded_potions=excluded).draw(POOL, 'ns:1', 4000):
            self.assertFalse({POTIONS[p] for p in f['state']['potions']} & set(excluded))

    def test_decks_holding_an_excluded_relic_or_card_are_never_drawn(self):
        starts = Starts(excluded_relics=('POTION_BELT',), excluded_cards=('PURITY',))
        fights = starts.draw(POOL, 'ns:1', 300)
        self.assertTrue(all(not starts.excludes(deck(f)) for f in fights))
        self.assertEqual({f['fight_id'].split(':')[-2] for f in fights}, {'low'})
        with self.assertRaises(ValueError):
            starts.draw(POOL[1:], 'ns:1', 1)
        for starts in (Starts(excluded_cards=('PURITY',)), Starts(excluded_relics=('POTION_BELT',))):
            kept = [i for i, d in enumerate(POOL) if not starts.excludes(d['state'])]
            self.assertEqual(starts.draw(POOL, 'ns:1', 300, weights=[1, 2, 3]),
                             starts.draw([POOL[i] for i in kept], 'ns:1', 300, weights=[i + 1 for i in kept]))

    def test_random_boss_draws_every_boss_of_the_starts_act(self):
        bosses = {1: {'SLIME_BOSS', 'THE_GUARDIAN', 'HEXAGHOST'}, 4: {'THE_HEART'}}
        pool = [dict(fight_id=f'act{act}', state=dict(POOL[0]['state'], act=act, encounter=0)) for act in bosses]
        met = {act: set() for act in bosses}
        for f in Starts(random_boss=True).draw(pool, 'ns:1', 300):
            met[f['state']['act']].add(ENCOUNTERS[f['state']['encounter']])
        self.assertEqual(met, bosses)

    def test_balanced_acts_are_drawn_equally_and_keep_weights_within_an_act(self):
        pool = [dict(fight_id=f'{act}-{i}', state=dict(POOL[0]['state'], act=act))
                for act, n in ((1, 9), (2, 1)) for i in range(n)]
        weights = [2.0] + [1.0] * 9
        drawn = Counter(f['fight_id'].split(':')[-2] for f in Starts(balance_acts=True).draw(pool, 'ns:1', 20000, weights))
        self.assertAlmostEqual(drawn['2-0'] / 20000, 0.5, delta=0.02)
        self.assertAlmostEqual(drawn['1-0'] / 20000, 0.1, delta=0.01)

    def test_unknown_exclusions_are_rejected(self):
        for excluded in (dict(excluded_potions=('PURITY',)), dict(excluded_relics=('PURITY',)),
                         dict(excluded_cards=('ELIXIR_POTION',))):
            with self.assertRaises(ValueError):
                Starts(**excluded)


if __name__ == '__main__':
    unittest.main()
