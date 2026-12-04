import unittest

import numpy as np

from . import native


def drain(run):
    while run.take_combat_end() is not None:
        pass


def first_combat(seed):
    run = native().Run(seed)
    for _ in range(20):
        if run.combat:
            return run
        drain(run)
        _, _, preferred = run.options()
        run.step(preferred)
    raise AssertionError('fixture could not reach its first fight')


class RunTests(unittest.TestCase):
    def test_reached_snapshot_restores_combat_and_next_decision(self):
        original = first_combat(17)
        original.step(0)
        drain(original)
        self.assertTrue(original.combat)
        clone = native().Run(original.seed)
        clone.restore(original.prefix)
        self.assertEqual((original.act, original.floor, original.hp, original.choices),
                         (clone.act, clone.floor, clone.hp, clone.choices))
        x, n = original.combat_tokens('inventory_v1')
        y, m = clone.combat_tokens('inventory_v1')
        self.assertEqual(n, m)
        np.testing.assert_array_equal(x, y)
        clone.step(0)
        self.assertNotEqual(clone.prefix, original.prefix)
        original.step(0)
        self.assertEqual(clone.prefix, original.prefix)
        for _ in range(512):
            finished = original.take_combat_end()
            self.assertEqual(finished, clone.take_combat_end())
            if finished is not None:
                return
            original.step(0)
            clone.step(0)
        self.fail('the restored combat did not finish')

    def test_completed_run_replays_to_the_same_terminal_state(self):
        run = native().Run(17)
        for _ in range(3000):
            drain(run)
            if run.ended:
                break
            run.step(0 if run.combat else run.options()[2])
        self.assertTrue(run.ended)
        self.assertFalse(run.capped)
        self.assertGreater(run.floor, 0)
        self.assertEqual([floor for floor, _ in run.floor_ends], list(range(run.floor + 1)))
        self.assertEqual(run.floor_ends[-1], (run.floor, 0))

        copy = native().Run(run.seed)
        copy.restore(run.prefix)
        self.assertEqual(copy.prefix, run.prefix)
        self.assertEqual(copy.floor_ends, run.floor_ends)
        self.assertEqual((copy.act, copy.floor, copy.hp, copy.ended, copy.won),
                         (run.act, run.floor, run.hp, run.ended, run.won))

    def test_completed_fight_emits_targets_for_every_sampled_decision(self):
        run = first_combat(17)
        for count in range(1, 513):
            run.step(0)
            outcome = run.take_combat_end()
            if outcome is not None:
                reward, targets = outcome
                self.assertEqual(len(targets), count)
                self.assertTrue(all(len(row) == 6 and row[0] == targets[0][0] for row in targets))
                self.assertTrue(reward == 0 or 1 <= reward <= 1.25)
                copy = native().Run(run.seed)
                copy.restore(run.prefix)
                self.assertEqual((run.floor, run.hp, run.ended, run.combat, run.choices),
                                 (copy.floor, copy.hp, copy.ended, copy.combat, copy.choices))
                if not run.ended and not run.combat:
                    state, actions, preferred = run.options()
                    other_state, other_actions, other_preferred = copy.options()
                    np.testing.assert_array_equal(state, other_state)
                    np.testing.assert_array_equal(actions, other_actions)
                    self.assertEqual(preferred, other_preferred)
                return
        self.fail('fight exceeded its tactical safety limit')


if __name__ == '__main__':
    unittest.main()
