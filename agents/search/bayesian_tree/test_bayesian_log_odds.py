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

    def test_deterministic_win_solves_branch_and_keeps_observed_siblings(self):
        result = self.infer(
            Node((1, 2, 3), Evaluation(.4, (.2, .8, -.5))),
            Node(evaluation=Evaluation(1., exact_terminal=True)),
            Node(evaluation=Evaluation(.35)),
            Node(),
        )
        lone = self.infer(Node(evaluation=Evaluation(.35)))
        self.assertEqual((result.states[0].mean, result.states[0].sd), (1., 0.))
        self.assertEqual((result.actions[0][0].mean, result.actions[0][0].sd), (1., 0.))
        self.assertEqual((result.states[1].mean, result.states[1].sd), (1., 0.))
        self.assertEqual(result.distributions.state_median(0), 1.)
        self.assertAlmostEqual(result.states[2].mean, lone.states[0].mean, places=10)
        self.assertAlmostEqual(result.states[2].sd, lone.states[0].sd, places=10)
        self.assertAlmostEqual(result.actions[0][1].mean, lone.states[0].mean, places=10)
        self.assertIsNone(result.states[3])
        self.assertIsNone(result.actions[0][2])
        self.assertIsNone(result.distributions.state_median(3))

    def test_deterministic_exact_loss_drops_out_of_branching_max(self):
        loss = Node(evaluation=Evaluation(0., exact_terminal=True))
        single = self.infer(Node((1, 2), Evaluation(.6, (.5, -.5))), loss, Node(evaluation=Evaluation(.75)))
        forced = self.infer(Node((1,), Evaluation(.6, (-.5,))), Node(evaluation=Evaluation(.75)))
        np.testing.assert_allclose(single.distributions.states[0], forced.distributions.states[0], atol=1e-12)
        np.testing.assert_allclose(single.distributions.states[2], forced.distributions.states[1], atol=1e-12)
        self.assertEqual((single.actions[0][0].mean, single.actions[0][0].sd), (0., 0.))
        self.assertEqual((single.states[1].mean, single.states[1].sd), (0., 0.))

        branch = self.infer(
            Node((1, 2, 3), Evaluation(.6, (.7, .2, -.3))),
            Node(evaluation=Evaluation(.75)),
            loss,
            Node(evaluation=Evaluation(.45)),
        )
        without_loss = self.infer(
            Node((1, 2), Evaluation(.6, (.7, -.3))),
            Node(evaluation=Evaluation(.75)),
            Node(evaluation=Evaluation(.45)),
        )
        np.testing.assert_allclose(branch.distributions.states[0], without_loss.distributions.states[0], atol=1e-12)
        np.testing.assert_allclose(branch.distributions.states[1], without_loss.distributions.states[1], atol=1e-12)
        np.testing.assert_allclose(branch.distributions.states[3], without_loss.distributions.states[2], atol=1e-12)
        self.assertEqual((branch.actions[0][1].mean, branch.actions[0][1].sd), (0., 0.))

        all_loss = self.infer(Node((1, 2), Evaluation(.6, (.2, -.2))), loss, loss)
        self.assertTrue(all(e.mean == 0. and e.sd == 0. for e in all_loss.states))
        self.assertEqual(all_loss.distributions.state_median(0), 0.)

    def test_deterministic_exact_outcome_propagates_into_sampled_worlds(self):
        win = Node(evaluation=Evaluation(1., exact_terminal=True))
        loss = Node(evaluation=Evaluation(0., exact_terminal=True))
        direct = self.infer(
            Node(evaluation=Evaluation(.5, (0.,)), actions=(ActionNode(1, 2, sampled=True),)),
            win,
            Node(evaluation=Evaluation(.4)),
        )
        nested = self.infer(
            Node(evaluation=Evaluation(.5, (0.,)), actions=(ActionNode(1, 2, sampled=True),)),
            Node((3, 4), Evaluation(.4, (.1, -.1))),
            Node(evaluation=Evaluation(.4)),
            win,
            Node(evaluation=Evaluation(.3)),
        )
        self.assertAlmostEqual(nested.states[0].mean, direct.states[0].mean, places=8)
        self.assertAlmostEqual(nested.states[0].sd, direct.states[0].sd, places=8)
        self.assertEqual((nested.states[1].mean, nested.states[1].sd), (1., 0.))
        self.assertIsNotNone(nested.states[4])

        chance_under_win = self.infer(
            Node(evaluation=Evaluation(.5, (.2, -.2)), actions=(ActionNode(1), ActionNode(2, 3, sampled=True))),
            win,
            win,
            loss,
        )
        self.assertEqual((chance_under_win.states[0].mean, chance_under_win.states[0].sd), (1., 0.))
        self.assertAlmostEqual(chance_under_win.actions[0][1].mean, .5, places=5)
        self.assertAlmostEqual(chance_under_win.actions[0][1].sd, 12 ** -.5, places=5)


if __name__ == '__main__':
    unittest.main()
