from functools import partial
import unittest
from unittest.mock import patch

from .session import Session, eval_duel_move
from .train_scorer import _continuation_target, _sts_successor_value_proxy


class ContinuationTests(unittest.TestCase):
    def test_continuation_can_switch_branches_and_pays_for_every_eval(self):
        s = Session(seed=1)
        fork = s.decision.clone()
        first = fork.step_by_key('0:0:0')
        s.execute_step(fork, first)
        grade = partial(eval_duel_move, s.game)
        a_1 = fork.best_move()
        g_1 = grade(a_1)
        price = .000001
        bought = []

        def execute(table, step):
            bought.append(step)
            s.execute_step(table, step)

        self.assertEqual(_continuation_target(fork, 1, price, execute, grade, g_1), 0)
        self.assertEqual(_continuation_target(fork, 4, 1., execute, grade, g_1), 0)
        self.assertFalse(bought)

        one_extra = fork.clone()
        self.assertAlmostEqual(_continuation_target(one_extra, 2, price, execute, grade, g_1), -price)
        rival, = bought
        self.assertEqual(rival.node_id, first.node_id)
        self.assertNotEqual(rival.action_idx, first.action_idx)
        self.assertEqual(one_extra.best_move(), a_1)

        bought.clear()
        target = _continuation_target(fork, 3, price, execute, grade, g_1)
        self.assertEqual(len(bought), 2)
        self.assertEqual(bought[0], rival)
        self.assertEqual(fork.best_move(), rival.action_idx)
        self.assertNotEqual(fork.best_move(), a_1)
        self.assertNotEqual(grade(fork.best_move()), g_1)
        self.assertAlmostEqual(target, grade(rival.action_idx) - g_1 - 2 * price)
        self.assertIsNotNone(fork.select(price, 1))  # Cap, not STOP, ended this fork.

    def test_native_proxy_uses_root_successors_and_caches_per_move(self):
        with patch('apps.voi_gym.train_scorer.exchange') as exchange:
            exchange.side_effect = [dict(value=v, chance=True) for v in (.2, .4, .6, .8)] + [
                dict(value=.7, chance=False)
            ]
            grade = partial(_sts_successor_value_proxy, None, cache={})
            self.assertAlmostEqual(grade(3), .5)
            self.assertAlmostEqual(grade(3), .5)
            self.assertAlmostEqual(grade(7), .7)
            self.assertEqual([c.args[1]['step'] for c in exchange.call_args_list], [
                dict(node=0, action=3, world=w) for w in (8, 9, 10, 11)
            ] + [dict(node=0, action=7, world=8)])
