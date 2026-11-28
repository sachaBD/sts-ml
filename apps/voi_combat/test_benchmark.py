import unittest

import numpy as np

from .benchmark import DecisionTable


class CombatAdapterTests(unittest.TestCase):
    def test_zero_budget_preserves_policy_including_ties(self):
        d = DecisionTable({'value': .5, 'logits': [-2, 3, 3, 1, 2]})
        self.assertIsNone(d.select(0, 0))
        self.assertEqual(d.best_move(), 1)

    def test_initial_candidates_cover_shortlist_with_unit_cost(self):
        logits = np.array([-1., .5, 1., 2., -4.])
        d = DecisionTable({'value': .5, 'logits': logits})
        rows = d.candidates(0., 1)
        self.assertEqual([r['action_idx'] for r in rows], list(d.actions))
        self.assertTrue(all(r['cost'] == 1 for r in rows))


if __name__ == '__main__':
    unittest.main()
