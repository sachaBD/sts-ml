"""Invariants of fights files, and of starts drawn from a pool, for any pool, name and variation."""
from collections import Counter
from pathlib import Path
import tempfile
import unittest

from sts_lightspeed.enums import CARDS, ENCOUNTERS, POTIONS

from .starts import EMPTY_POTION_SLOT, POTION_BELT, Starts, read_fights, write_fights

PURITY = dict(id=CARDS.index('PURITY'), upgraded=False, misc=0)
POOL = [dict(fight_id=name, start=dict(hp=hp, max_hp=80, seed=0, ascension=20, relics=relics, potion_capacity=2,
                                       potions=[EMPTY_POTION_SLOT] * 2, deck=deck))
        for name, hp, relics, deck in (('low', 2, [], []), ('mid', 40, [], [PURITY]),
                                       ('full', 80, [dict(id=POTION_BELT, data=0)], []))]
DECKS = {d['fight_id']: d['start'] for d in POOL}
SEEDS = {'seed', 'misc_rng', 'potion_rng'}
VARIED = SEEDS | {'hp', 'potion_capacity', 'potions'}


def deck(fight):
    return DECKS[fight['fight_id'].split(':')[-2]]


class DrawInvariants(unittest.TestCase):
    def test_fights_are_freshly_seeded_pool_decks(self):
        fights = Starts(hp_jitter=0.1, potions=True).draw(POOL, 'ns:1', 300)
        self.assertEqual(len(fights), 300)
        self.assertEqual(len({f['fight_id'] for f in fights}), len(fights))
        self.assertEqual(len({f['start']['seed'] for f in fights}), len(fights))
        stable = lambda start: {k: v for k, v in start.items() if k not in VARIED}
        for f in fights:
            self.assertEqual(stable(f['start']), stable(deck(f)))

    def test_a_name_always_draws_the_same_fights(self):
        self.assertEqual(Starts(hp_jitter=0.1).draw(POOL, 'ns:1', 50), Starts(hp_jitter=0.1).draw(POOL, 'ns:1', 50))

    def test_hp_stays_playable(self):
        for hp_jitter in (0, 0.1, 2):
            for f in Starts(hp_jitter).draw(POOL, 'ns:1', 300):
                self.assertTrue(1 <= f['start']['hp'] <= f['start']['max_hp'])
                if not hp_jitter:
                    self.assertEqual(f['start']['hp'], deck(f)['hp'])

    def test_excluded_potions_are_never_drawn(self):
        excluded = ('ELIXIR_POTION', 'GAMBLERS_BREW')
        for f in Starts(potions=True, excluded_potions=excluded).draw(POOL, 'ns:1', 4000):
            self.assertFalse({POTIONS[p] for p in f['start']['potions']} & set(excluded))

    def test_decks_holding_an_excluded_relic_or_card_are_never_drawn(self):
        starts = Starts(excluded_relics=('POTION_BELT',), excluded_cards=('PURITY',))
        fights = starts.draw(POOL, 'ns:1', 300)
        self.assertTrue(all(not starts.excludes(deck(f)) for f in fights))
        self.assertEqual({f['fight_id'].split(':')[-2] for f in fights}, {'low'})
        with self.assertRaises(ValueError):
            starts.draw(POOL[1:], 'ns:1', 1)
        for starts in (Starts(excluded_cards=('PURITY',)), Starts(excluded_relics=('POTION_BELT',))):
            kept = [i for i, d in enumerate(POOL) if not starts.excludes(d['start'])]
            self.assertEqual(starts.draw(POOL, 'ns:1', 300, weights=[1, 2, 3]),
                             starts.draw([POOL[i] for i in kept], 'ns:1', 300, weights=[i + 1 for i in kept]))

    def test_random_boss_draws_every_boss_of_the_starts_act(self):
        bosses = {1: {'SLIME_BOSS', 'THE_GUARDIAN', 'HEXAGHOST'}, 4: {'THE_HEART'}}
        pool = [dict(fight_id=f'act{act}', start=dict(POOL[0]['start'], act=act, encounter=0)) for act in bosses]
        met = {act: set() for act in bosses}
        for f in Starts(random_boss=True).draw(pool, 'ns:1', 300):
            met[f['start']['act']].add(ENCOUNTERS[f['start']['encounter']])
        self.assertEqual(met, bosses)

    def test_balanced_acts_are_drawn_equally_and_keep_weights_within_an_act(self):
        pool = [dict(fight_id=f'{act}-{i}', start=dict(POOL[0]['start'], act=act))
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


class FightsFile(unittest.TestCase):
    FIGHT = dict(fight_id='deck:0', start=dict(
        seed=2 ** 64 - 1, ascension=20, act=4, floor=56, encounter=ENCOUNTERS.index('THE_HEART'), cur_room=6,
        last_room=3, burning_elite_buff=-1, hp=1, max_hp=999, gold=0, misc_rng=dict(counter=7, seed0=2 ** 63, seed1=0),
        potion_rng=dict(counter=0, seed0=1, seed1=2 ** 64 - 1), potion_capacity=4, potions=[EMPTY_POTION_SLOT] * 4,
        relics=[dict(id=POTION_BELT, data=3)], deck=[PURITY, dict(PURITY, upgraded=True)], bottled=[1, -1, -1]))

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / 'fights.parquet'

    def test_fights_read_back_as_written(self):
        write_fights(self.path, [self.FIGHT])
        self.assertEqual(read_fights(self.path), [self.FIGHT])

    def test_a_fight_must_have_exactly_the_start_fields(self):
        missing = dict(self.FIGHT, start={k: v for k, v in self.FIGHT['start'].items() if k != 'gold'})
        for fight in (missing, dict(self.FIGHT, cohort='extra')):
            with self.assertRaises(ValueError):
                write_fights(self.path, [fight])


if __name__ == '__main__':
    unittest.main()
