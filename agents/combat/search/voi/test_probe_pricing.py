import unittest

from .backup import BackupConfig, ObservationModel, estimate_tree, root_after_eval
from .probe_forecast import EvalContext, EvalResult, LocalForecast
from .probe_pricing import buy_eval, price_evals
from .stateless import StatelessDecision


def observe(decision, node, action, **result):
    step = next(s for s in decision.tree.frontier() if (s.node_id, s.action_idx) == (node, action))
    decision.observe_step(step, **result)


class OneEvalTests(unittest.TestCase):
    def test_refining_one_world_can_change_the_root_move(self):
        decision = StatelessDecision(dict(value=.60, logits=(0., -1.), actions=('A', 'B')),
                                     config=BackupConfig(chance_prior_count=0.), max_worlds=2)
        observe(decision, 0, 0, value=.60, chance=False, terminal=True)
        observe(decision, 0, 1, value=.50, chance=True, terminal=True)
        observe(decision, 0, 1, value=.62, chance=True, actions=('Probe',), logits=(0.,),
                thinking=(.01, .03, .07, .10))
        tree = decision.tree
        base = estimate_tree(tree, decision.config)
        self.assertAlmostEqual(base.root_values[1], .56)
        self.assertEqual(decision.best_move(), 0)

        def forecast(context):
            self.assertEqual(context.thinking, (.01, .03, .07, .10))
            self.assertEqual(context.edge_prior, 1.)
            return (EvalResult(.78, .5), EvalResult(.46, .5))

        row, = price_evals(tree, forecast, decision.config)
        self.assertEqual(row.step.world, 1)
        self.assertAlmostEqual(row.uplift, .02)
        self.assertIsNone(buy_eval((row,), row.uplift))
        self.assertEqual(buy_eval((row,), .019), row.step)
        self.assertEqual(price_evals(tree, forecast, decision.config), (row,))
        self.assertEqual(estimate_tree(tree, decision.config), base)
        self.assertEqual(decision.best_move(), 0)

    def test_new_world_forecast_uses_same_average_as_real_observation(self):
        decision = StatelessDecision(dict(value=.55, logits=(0., -1.)))
        observe(decision, 0, 0, value=.60, chance=False, terminal=True)
        observe(decision, 0, 1, value=.50, chance=True, terminal=True)
        row, = decision.candidates()
        self.assertEqual(row.step.kind, 'sample')
        tree = decision.tree
        base = estimate_tree(tree, decision.config)
        hypothetical = root_after_eval(tree, decision.config, base, row.step, .72)
        decision.observe_step(row.step, value=.72, chance=True, terminal=True)
        actual = estimate_tree(tree, decision.config)
        self.assertAlmostEqual(hypothetical.action_values[1], actual.root_values[1])

    def test_information_that_cannot_change_a_decision_is_free_to_skip(self):
        decision = StatelessDecision(dict(value=.50, logits=(0., -1.)))
        observe(decision, 0, 0, value=.90, chance=False, terminal=True)
        fn = lambda c: (EvalResult(c.edge_value + .1, .5), EvalResult(c.edge_value - .1, .5))
        row, = price_evals(decision.tree, fn, decision.config)
        self.assertEqual(row.uplift, 0.)
        self.assertIsNone(buy_eval((row,), 0.))

    def test_baseline_forecast_stays_centered_near_probability_boundaries(self):
        for center in (0., .01, .50, .99, 1.):
            context = EvalContext('expand', center, center, 1., 0., (), 0, .2, ())
            results = tuple(LocalForecast(.08)(context))
            self.assertTrue(all(0 <= r.value <= 1 for r in results))
            self.assertAlmostEqual(sum(r.probability for r in results), 1.)
            self.assertAlmostEqual(sum(r.value * r.probability for r in results), center)


class CorrelatedObservationTests(unittest.TestCase):
    def decision(self, **settings):
        return StatelessDecision(dict(value=.6, logits=(0., -.5), actions=('A', 'B')),
                                 config=BackupConfig(observation_model=ObservationModel(**settings)))

    def test_initial_signal_moves_sibling_but_deeper_tactics_do_not(self):
        decision = self.decision()
        before = estimate_tree(decision.tree, decision.config).root_values
        observe(decision, 0, 0, value=.48, chance=False, logits=(0.,), actions=('finish',))
        initial = estimate_tree(decision.tree, decision.config).root_values
        self.assertLess(initial[1], before[1])
        self.assertGreater(initial[0], .48)  # Indirect NN signal gets finite weight.
        observe(decision, 1, 0, value=1., chance=False, terminal=True)
        deeper = estimate_tree(decision.tree, decision.config).root_values
        self.assertGreater(deeper[0], initial[0])
        self.assertEqual(deeper[1], initial[1])

    def test_first_world_and_terminal_observations_match_counterfactuals(self):
        for chance, exact, signal in ((False, True, 0.), (False, False, .44),
                                      (True, True, 0.), (True, False, .44)):
            with self.subTest(chance=chance, exact=exact):
                decision = self.decision()
                for _ in range(2 if chance else 1):
                    tree = decision.tree
                    step = next(s for s in tree.frontier() if s.action_idx == 0 and s.node_id == 0)
                    base = estimate_tree(tree, decision.config)
                    hypothetical = root_after_eval(tree, decision.config, base, step, signal,
                                                   chance=chance, exact=exact)
                    kwargs = {} if exact else dict(logits=(0.,), actions=('continue',))
                    decision.observe_step(step, value=signal, chance=chance, terminal=exact, **kwargs)
                    actual = estimate_tree(tree, decision.config).nodes[0]
                    self.assertEqual(hypothetical, actual)
                    if exact:
                        self.assertEqual(actual.action_values[0] == 0, not chance)

    def test_unresolved_low_value_edge_has_non_degenerate_forecast(self):
        decision = StatelessDecision(dict(value=.01, logits=(0., -1.)),
                                     config=BackupConfig(observation_model=ObservationModel()))
        rows = decision.candidates()
        challenger = next(r for r in rows if r.step.action_idx == 1)
        self.assertGreater(challenger.context.signal_mean, 0.)
        self.assertGreater(challenger.context.signal_sd, 0.)
        self.assertEqual(rows, decision.candidates())


if __name__ == '__main__':
    unittest.main()
