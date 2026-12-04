import unittest

from .targets import Objective, value_targets


def episode(outcome, terminal_floor, boundaries, *, start_floor=0, clear_floor=None):
    return {'outcome': outcome, 'floor': terminal_floor, 'start_floor': start_floor,
            'act3_clear_floor': clear_floor,
            'floor_ends': [{'floor': floor, 'hp': hp} for floor, hp in boundaries]}


class ValueTargetsTest(unittest.TestCase):
    def test_death_preserves_zero_hp_and_masks_unobserved_floors(self):
        row = episode('death', 8, [(5, 36), (6, 18), (7, 3), (8, 0)], start_floor=5)
        targets = value_targets(row, 6, Objective.ACT3)
        self.assertEqual(targets.outcome_class, 8)
        self.assertEqual(targets.current_floor_hp, 18)
        self.assertEqual({i: hp for i, hp in enumerate(targets.future_floor_hp) if hp is not None}, {7: 3, 8: 0})
        self.assertEqual(value_targets(row, 8, Objective.ACT3).current_floor_hp, 0)

    def test_cap_censors_the_outcome_and_unfinished_hp(self):
        row = episode('capped', 8, [(6, 18), (7, 3)])
        targets = value_targets(row, 6, Objective.HEART)
        self.assertIsNone(targets.outcome_class)
        self.assertEqual(targets.future_floor_hp[7:9], (3, None))
        self.assertIsNone(value_targets(row, 8, Objective.HEART).current_floor_hp)

    def test_act3_success_is_independent_of_later_heart_outcome(self):
        for outcome in ('heart_win', 'death', 'capped', 'act3_clear'):
            with self.subTest(outcome=outcome):
                final = 52 if outcome == 'act3_clear' else 56
                row = episode(outcome, final, [(50, 16), (51, 7), (52, 60)], clear_floor=51)
                act3 = value_targets(row, 50, Objective.ACT3)
                self.assertEqual(act3.outcome_class, Objective.ACT3.success_class)
                self.assertEqual(act3.future_floor_hp[-1], 7)
                heart = value_targets(row, 50, Objective.HEART)
                self.assertEqual(heart.future_floor_hp[52], 60)
                expected = {'heart_win': Objective.HEART.success_class, 'capped': None}.get(outcome, final)
                self.assertEqual(heart.outcome_class, expected)


if __name__ == '__main__':
    unittest.main()
