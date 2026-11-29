import unittest

from .backup import BackupConfig, estimate_tree
from .chance_lookahead import tree_with_observation
from .probe_forecast import EvalResult
from .probe_pricing import buy_eval, price_evals
from .stateless import StatelessDecision


def two_point_world_forecast(context):
    return tuple(EvalResult(context.edge_value + shift, .5) for shift in (-.09, .09))


class ChanceLookaheadTests(unittest.TestCase):
    def test_pays_for_information_that_can_make_a_second_draw_worthwhile(self):
        decision = StatelessDecision(dict(value=.60, logits=(0., -1.)),
                                     config=BackupConfig(chance_prior_count=0.),
                                     forecast=two_point_world_forecast, max_worlds=3,
                                     chance_lookahead=True)
        a, b = decision.tree.frontier()
        decision.observe_step(a, value=.60, chance=False, terminal=True)
        decision.observe_step(b, value=.56, chance=True, terminal=True)
        before = estimate_tree(decision.tree, decision.config)
        row, = decision.candidates()
        price = .003
        self.assertLess(row.uplift, price)
        self.assertIsNone(decision.select(price, remaining=1))
        self.assertEqual(decision.select(price, remaining=2), row.step)
        self.assertEqual(decision.select(price, remaining=2), row.step)
        self.assertEqual(estimate_tree(decision.tree, decision.config), before)

        # The first outcome can either shut down the plan or make the second draw pay.
        for value, should_continue in ((.47, False), (.65, True)):
            with self.subTest(value=value):
                observed = tree_with_observation(decision.tree, row.step, EvalResult(value, 1., exact=True), chance=True)
                next_probe, = observed.frontier()
                rows = price_evals(observed, decision.forecast, decision.config)
                self.assertEqual(buy_eval(rows, price), next_probe if should_continue else None)


if __name__ == '__main__':
    unittest.main()
