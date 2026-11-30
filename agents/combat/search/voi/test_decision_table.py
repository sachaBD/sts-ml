import unittest

from .decision_table import PlayRow, ProbeRow, build_decision_table, choose_row
from .estimation import ObservationModel
from .information_value import (PossibleObservation, ProbePrediction, expected_root_uplift,
                                possible_observations, predict_probe)
from .tree_estimates import EstimateConfig, estimate_tree, root_after_eval
from .tree_observations import record_probe, start_tree


def observe(tree, node, action, **result):
    step = next(s for s in tree.frontier() if (s.node_id, s.action_idx) == (node, action))
    record_probe(tree, step, **result)


class DecisionTableTests(unittest.TestCase):
    def test_play_and_probes_compete_in_the_same_table(self):
        tree = start_tree(dict(value=.5, logits=(0., -.1)))
        play, *probes = build_decision_table(tree, 0., remaining=1)
        self.assertEqual(play, PlayRow(move=0, win_probability=.5, score=0.))
        self.assertEqual({row.step for row in probes}, set(tree.frontier()))
        best = choose_row((play, *probes))
        self.assertIsInstance(best, ProbeRow)
        with_tie = build_decision_table(tree, best.score, remaining=1)
        self.assertIsInstance(choose_row(with_tie), PlayRow)
        self.assertEqual(build_decision_table(tree, 0., remaining=0), (play,))

    def test_probe_uplift_chooses_after_each_outcome_before_averaging(self):
        config = EstimateConfig(prior_scale=.04)
        tree = start_tree(dict(value=.60, logits=(0., -1.)))
        observe(tree, 0, 0, value=.60, chance=False, terminal=True)
        step, = tree.frontier()
        base = estimate_tree(tree, config)
        results = (PossibleObservation(.64, .5, exact=True), PossibleObservation(.48, .5, exact=True))
        self.assertAlmostEqual(expected_root_uplift(tree, config, base, step, results), .02)
        self.assertEqual(tree.frontier(), [step])

    def test_information_that_cannot_change_a_decision_is_free_to_skip(self):
        tree = start_tree(dict(value=.50, logits=(0., -1.)))
        observe(tree, 0, 0, value=.90, chance=False, terminal=True)
        rows = build_decision_table(tree, 0., remaining=1)
        self.assertIsInstance(choose_row(rows), PlayRow)

    def test_forecast_stays_centered_near_probability_boundaries(self):
        for center in (0., .01, .50, .99, 1.):
            results = tuple(possible_observations(ProbePrediction(center, .2, ())))
            self.assertTrue(all(0 <= r.value <= 1 for r in results))
            self.assertAlmostEqual(sum(r.probability for r in results), 1.)
            self.assertAlmostEqual(sum(r.value * r.probability for r in results), center)

    def test_initial_signal_moves_sibling_but_deeper_tactics_do_not(self):
        tree = start_tree(dict(value=.6, logits=(0., -.5)))
        before = estimate_tree(tree).root_values
        observe(tree, 0, 0, value=.48, chance=False, logits=(0.,), actions=('finish',))
        initial = estimate_tree(tree).root_values
        self.assertLess(initial[1], before[1])
        self.assertGreater(initial[0], .48)
        observe(tree, 1, 0, value=1., chance=False, terminal=True)
        deeper = estimate_tree(tree).root_values
        self.assertGreater(deeper[0], initial[0])
        self.assertEqual(deeper[1], initial[1])

    def test_first_probe_ignores_world_spread_until_chance_is_observed(self):
        tree = start_tree(dict(value=.6, logits=(0.,)))
        config = EstimateConfig()
        noisier = EstimateConfig(observation_model=ObservationModel(world_sd=.24))
        step, = tree.frontier()
        base = estimate_tree(tree)
        self.assertEqual(predict_probe(tree, step, base, config),
                         predict_probe(tree, step, base, noisier))

        record_probe(tree, step, value=.44, chance=True, terminal=True)
        sample, = tree.frontier()
        self.assertNotEqual(sample.world, step.world)
        base = estimate_tree(tree)
        self.assertGreater(predict_probe(tree, sample, base, noisier).signal_sd,
                           predict_probe(tree, sample, base, config).signal_sd)

    def test_expansion_and_resampling_match_counterfactuals(self):
        for chance, exact, signal in ((False, True, 0.), (False, False, .44),
                                      (True, True, 0.), (True, False, .44)):
            with self.subTest(chance=chance, exact=exact):
                tree = start_tree(dict(value=.6, logits=(0., -.5)))
                kwargs = {} if exact else dict(logits=(0.,), actions=('continue',))
                if chance:
                    observe(tree, 0, 0, value=signal, chance=True, terminal=exact, **kwargs)
                step = next(s for s in tree.frontier() if s.action_idx == 0 and s.node_id == 0)
                base = estimate_tree(tree)
                hypothetical = root_after_eval(tree, EstimateConfig(), base, step, signal, exact=exact)
                self.assertEqual(estimate_tree(tree), base)
                record_probe(tree, step, value=signal, chance=chance, terminal=exact, **kwargs)
                actual = estimate_tree(tree).nodes[0]
                self.assertEqual(hypothetical, actual)
                if exact:
                    self.assertEqual(actual.action_values[0] == 0, not chance)

    def test_unresolved_low_value_edge_has_non_degenerate_forecast(self):

        tree = start_tree(dict(value=.01, logits=(0., -1.)))
        rows = build_decision_table(tree, 0., remaining=1)
        challenger = next(r for r in rows if isinstance(r, ProbeRow) and r.step.action_idx == 1)
        prediction = predict_probe(tree, challenger.step, estimate_tree(tree), EstimateConfig())
        self.assertGreater(prediction.signal_mean, 0.)
        self.assertGreater(prediction.signal_sd, 0.)
        self.assertEqual(rows, build_decision_table(tree, 0., remaining=1))


if __name__ == '__main__':
    unittest.main()
