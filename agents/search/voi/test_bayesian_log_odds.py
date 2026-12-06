import unittest

import numpy as np
from scipy.special import expit, logit

from .bayesian_grid import infer_grid_posterior
from .bayesian_max_backup import ActionNode, Evaluation, Node, Noise, Settings, Tree


class BayesianLogOddsTest(unittest.TestCase):
    settings = Settings(Noise(.4, .4), logit_gap_scale=.4, gap_sd=.8)

    def infer(self, *nodes):
        return infer_grid_posterior(Tree(nodes), self.settings, keep_distributions=True)

    def test_lone_reading_and_unobserved_actions_have_same_root_posterior(self):
        for value in (1e-5, .3, .9, 1 - 1e-5):
            with self.subTest(value=value):
                lone = self.infer(Node(evaluation=Evaluation(value)))
                fork = self.infer(Node((1, 2, 3), Evaluation(value, (1., 0., -1.))), Node(), Node(), Node())
                for result in (lone, fork):
                    self.assertAlmostEqual(result.distributions.state_median(0), value, places=12)
                np.testing.assert_allclose(lone.distributions.states[0], fork.distributions.states[0], atol=1e-12)

    def test_forced_children_add_only_independent_noise_evidence(self):
        self.settings = Settings(Noise(.4, .4, miss_prob=0.))
        for child in (.9, .6):
            with self.subTest(child=child):
                result = self.infer(Node((1,), Evaluation(.9, (0.,))), Node(evaluation=Evaluation(child)))
                dist = result.distributions
                center = (logit(.9) + logit(child)) / 2
                variance = self.settings.noise.shared_sd**2 + self.settings.noise.node_sd**2 / 2
                self.assertAlmostEqual(dist.state_median(0), expit(center), delta=3e-5)
                np.testing.assert_allclose(dist.states[0], dist.states[1], atol=1e-12)
                self.assertAlmostEqual(np.dot(dist.states[0], (np.array(dist.log_odds) - center)**2), variance, places=9)

    def test_shift_equivariance_applies_to_observed_descendants(self):
        def fork(shift):
            values = expit(logit([.7, .8, .42]) + shift)
            return self.infer(Node((1, 2), Evaluation(values[0], (.6, 0.))),
                              Node(evaluation=Evaluation(values[1])), Node(evaluation=Evaluation(values[2])))

        base, shifted = fork(0.).distributions, fork(2.).distributions
        np.testing.assert_allclose(np.array(shifted.log_odds) - base.log_odds, 2., atol=1e-12)
        np.testing.assert_allclose(base.states, shifted.states, atol=1e-12)

    def test_rounded_endpoints_are_revisable_but_exact_terminals_are_not(self):
        for endpoint in (0., 1.):
            with self.subTest(endpoint=endpoint):
                alone = self.infer(Node(evaluation=Evaluation(endpoint)))
                revised = self.infer(Node((1,), Evaluation(endpoint, (0.,))), Node(evaluation=Evaluation(.5)))
                self.assertLess(abs(revised.distributions.state_median(0) - .5),
                                abs(alone.distributions.state_median(0) - .5))
                exact = self.infer(Node((1,), Evaluation(.5, (0.,))),
                                   Node(evaluation=Evaluation(endpoint, exact_terminal=True)))
                self.assertTrue(all(e.mean == endpoint and e.sd == 0 for e in exact.states))
                self.assertEqual(exact.distributions.state_median(0), endpoint)

    def test_bad_sibling_keeps_its_reading_and_barely_moves_its_parent(self):
        good = Node((1, 2), Evaluation(.9, (0., 0.))), Node(evaluation=Evaluation(.9))
        alone = self.infer(*good, Node()).distributions
        bad = self.infer(*good, Node(evaluation=Evaluation(.01))).distributions
        self.assertLess(abs(bad.state_median(0) - alone.state_median(0)), .01)
        self.assertLess(bad.state_median(2), .05)

    def test_exact_terminals_sit_beside_other_moves(self):
        loss = self.infer(Node((1, 2), Evaluation(.9, (0., 0.))), Node(evaluation=Evaluation(.9)),
                          Node(evaluation=Evaluation(0., exact_terminal=True))).distributions
        unevaluated = self.infer(Node((1, 2), Evaluation(.9, (0., 0.))), Node(evaluation=Evaluation(.9)),
                                 Node()).distributions
        self.assertLess(abs(loss.state_median(0) - unevaluated.state_median(0)), .01)
        # A misread root does not move its other move's reading through the shared error.
        win = self.infer(Node((1, 2), Evaluation(.7, (0., 0.))), Node(evaluation=Evaluation(1., exact_terminal=True)),
                         Node(evaluation=Evaluation(.6)))
        self.assertEqual((win.states[0].mean, win.states[0].sd), (1., 0.))
        self.assertAlmostEqual(win.distributions.state_median(2), .6, delta=.05)
        worlds = ActionNode(outcomes=((1, .5), (2, .5)))
        chance = self.infer(Node(evaluation=Evaluation(.5, (0.,)), actions=(worlds,)),
                            Node(evaluation=Evaluation(0., exact_terminal=True)), Node(evaluation=Evaluation(.8)))
        self.assertAlmostEqual(chance.states[0].mean, .5 * chance.states[2].mean, delta=2e-3)

    def test_raw_logit_is_used_instead_of_rounded_probability(self):
        raw = self.infer(Node(evaluation=Evaluation(1., value_logit=8.)))
        probability = self.infer(Node(evaluation=Evaluation(expit(8.))))
        self.assertAlmostEqual(raw.distributions.state_median(0), probability.distributions.state_median(0), places=12)

    def test_wide_unevaluated_expansion_keeps_existing_posteriors(self):
        nodes = (Node((1, 2), Evaluation(.65, (.6, -.1))), Node(evaluation=Evaluation(.56)), Node())
        expanded = (*nodes[:2], Node(tuple(range(3, 19))), *(Node() for _ in range(16)))
        before, after = self.infer(*nodes).distributions, self.infer(*expanded).distributions
        np.testing.assert_allclose(before.states, after.states[:3], atol=1e-12)

    def test_requires_root_reading(self):
        with self.assertRaisesRegex(ValueError, 'root evaluation'):
            self.infer(Node())
    def test_chance_averages_probabilities_and_sends_evidence_down(self):
        action = ActionNode(outcomes=((1, .25), (2, .75)))
        root = Node(evaluation=Evaluation(.65, (0.,)), actions=(action,))
        unobserved = self.infer(root, Node(), Node())
        lone = self.infer(Node(evaluation=Evaluation(.65)))
        np.testing.assert_allclose(unobserved.distributions.states[0], lone.distributions.states[0], atol=1e-12)

        observed = self.infer(root, Node(evaluation=Evaluation(.8)), Node(evaluation=Evaluation(.3)))
        parent, first, second = (e.mean for e in observed.states)
        self.assertAlmostEqual(parent, .25 * first + .75 * second, delta=2e-3)
        np.testing.assert_allclose(observed.distributions.states[0], observed.distributions.actions[0][0], atol=1e-12)
        higher = self.infer(Node(evaluation=Evaluation(.8, (0.,)), actions=(action,)),
                            Node(evaluation=Evaluation(.8)), Node(evaluation=Evaluation(.3)))
        self.assertGreater(higher.states[2].mean, second)


if __name__ == '__main__':
    unittest.main()
