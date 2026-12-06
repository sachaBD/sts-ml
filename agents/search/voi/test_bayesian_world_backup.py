import unittest

import numpy as np
from scipy.special import expit

from .bayesian_grid import infer_grid_posterior
from .bayesian_max_backup import ActionNode, Evaluation, Node, Noise, Settings, Tree
from .bayesian_world_backup import WorldBackup, WorldModel, world_kernel


class SampledWorldTest(unittest.TestCase):
    def infer(self, root, *worlds, children=None, shared_sd=.4):
        action = ActionNode(*(children or range(1, len(worlds) + 1)), sampled=True)
        tree = Tree((Node(evaluation=Evaluation(root, (0.,)), actions=(action,)), *worlds))
        return infer_grid_posterior(tree, Settings(Noise(shared_sd, .4)), keep_distributions=True)

    def test_more_independent_worlds_at_same_outcome_mix_reduce_uncertainty(self):
        win, loss = (Node(evaluation=Evaluation(v, exact_terminal=True)) for v in (1., 0.))
        few = self.infer(.5, win, loss)
        many = self.infer(.5, *((win, loss) * 10))
        self.assertAlmostEqual(few.states[0].mean, .5)
        self.assertAlmostEqual(many.states[0].mean, .5)
        self.assertLess(0., many.states[0].sd)
        self.assertLess(many.states[0].sd, few.states[0].sd)
        np.testing.assert_allclose(few.distributions.actions[0][0], few.distributions.states[0], atol=1e-12)
        self.assertEqual((few.states[1].mean, few.states[2].mean), (1., 0.))
        self.assertEqual(few.distributions.state_median(1), 1.)

    def test_exact_worlds_follow_bernoulli_likelihood_even_with_a_high_root_reading(self):
        win, loss = (Node(evaluation=Evaluation(v, exact_terminal=True)) for v in (1., 0.))
        result = self.infer(.999999, win, loss)
        axis = np.asarray(result.distributions.log_odds)
        center = axis[len(axis) // 2]
        expected = np.exp(-.5 * (axis - center)**2 / (.4**2 + .4**2)) * expit(axis) * expit(-axis)
        np.testing.assert_allclose(result.distributions.states[0], expected / expected.sum(), atol=1e-12)

    def test_unobserved_worlds_and_duplicate_particle_add_no_evidence(self):
        sample = Node(evaluation=Evaluation(.8))
        first = self.infer(.5, sample)
        padding = self.infer(.5, sample, Node(), Node())
        duplicate = self.infer(.5, sample, children=(1, 1))
        for result in (padding, duplicate):
            np.testing.assert_allclose(first.distributions.states[0], result.distributions.states[0], atol=1e-12)
            self.assertAlmostEqual(first.action_world_sd[0][0], result.action_world_sd[0][0])
        self.assertGreater(first.states[1].mean, first.states[0].mean)
        self.assertGreater(self.infer(.7, sample).states[1].mean, first.states[1].mean)

    def test_sampled_worlds_change_the_chance_action_not_the_choice_rule(self):
        action = ActionNode(*range(2, 12), sampled=True)
        root = Node(evaluation=Evaluation(.6, (0., 0.)), actions=(action, ActionNode(1)))
        strike = Node(evaluation=Evaluation(.6))
        for value in (0., 1.):
            world = Node(evaluation=Evaluation(value, exact_terminal=True))
            result = infer_grid_posterior(Tree((root, strike, *((world,) * 10))), Settings(Noise(.4, .4)))
            chance, deterministic = result.actions[0]
            self.assertAlmostEqual(deterministic.mean, result.states[1].mean)
            self.assertGreaterEqual(result.states[0].mean, max(deterministic.mean, chance.mean) - 1e-12)
            self.assertEqual(chance.mean > deterministic.mean, bool(value))
        self.assertAlmostEqual(result.action_world_sd[0][0], self.infer(.6, Node()).action_world_sd[0][0])

    def test_dispersed_readings_increase_inferred_spread_and_action_uncertainty(self):
        for shared in (0., .4):
            with self.subTest(shared_sd=shared):
                tight = self.infer(.5, *(Node(evaluation=Evaluation(v)) for v in (.45, .50, .55)), shared_sd=shared)
                wide = self.infer(.5, *(Node(evaluation=Evaluation(v)) for v in (.20, .50, .80)), shared_sd=shared)
                for result in (tight, wide):
                    self.assertAlmostEqual(result.actions[0][0].mean, .5)
                self.assertLess(tight.action_world_sd[0][0], wide.action_world_sd[0][0])
                self.assertLess(tight.actions[0][0].sd, wide.actions[0][0].sd)

    def test_world_model_centers_on_mean_probability_and_downward_excludes_own_evidence(self):
        axis = np.linspace(-14., 14., 401)
        kernel = world_kernel(axis, 1.)
        p = expit(axis)
        np.testing.assert_allclose((kernel @ p)[100:-100], p[100:-100], atol=2e-5)
        bias = np.array([-.2, .3])[:, None]
        outside = np.exp(-(axis + bias)**2 + bias)
        a, b = np.exp(-(axis + bias - 1)**2), np.exp(-(axis + bias + .7)**2)
        model = WorldModel(axis, 1.)
        backup = WorldBackup(model, (1, 2, 3), {1: a, 2: b}, {3: 1.})
        components = list(zip(np.exp(model.log_prior.ravel()), model.kernels, strict=True))
        masses = [prior * p * (a @ k.T) * (b @ k.T) for prior, k in components]
        up = sum(masses)
        np.testing.assert_allclose(backup.upward, up / up.max(), atol=1e-12)
        spread_weights = np.array([(outside * mass).sum() for mass in masses])
        self.assertAlmostEqual(backup.spread_mean(outside), model.spreads @ spread_weights / spread_weights.sum())
        down = dict(backup.downward(outside))
        self.assertEqual(set(down), {1, 2})
        for child, sibling in ((1, b), (2, a)):
            exact = sum(prior * (outside * p * (sibling @ k.T)) @ k for prior, k in components)
            np.testing.assert_allclose(down[child] / down[child].sum(), exact / exact.sum(), atol=1e-12)


if __name__ == '__main__':
    unittest.main()
