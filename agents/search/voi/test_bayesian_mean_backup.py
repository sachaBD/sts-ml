import unittest

import numpy as np

from .bayesian_grid import infer_probability_grid_posterior
from .bayesian_max_backup import ActionNode, Evaluation, Node, Noise, Settings, Tree, infer
from .bayesian_mean_backup import MeanBackup


class BayesianMeanBackupTest(unittest.TestCase):
    def test_downward_is_adjoint_and_excludes_target_evidence(self):
        outcomes = [np.array([[.4, .2, .1], [.5, .7, .9]]), np.array([[.9, .1, .2], [.2, .7, .8]]),
                    np.array([[.5, .6, .3], [.9, .4, .1]])]
        weights = (.2, .3, .5)
        outside = np.array([[.1, .5, .9], [.7, .5, .1]])
        backup = MeanBackup(weights, outcomes)
        messages = backup.downward(outside)
        for i, message in enumerate(messages):
            np.testing.assert_allclose((outcomes[i] * message).sum(axis=1), (backup.upward * outside).sum(axis=1))
            revised = outcomes.copy()
            revised[i] = np.ones_like(outcomes[i])
            np.testing.assert_allclose(MeanBackup(weights, revised).downward(outside)[i], message)
        np.testing.assert_allclose(MeanBackup(weights, [np.ones_like(m) for m in outcomes]).upward, 1.)

    def test_duplicate_outcomes_and_unit_weight(self):
        self.assertEqual(ActionNode(outcomes=((1, .25), (1, .75))), ActionNode(1))
        with self.assertRaises(ValueError):
            ActionNode(outcomes=((1, .25), (2, .5)))
        settings = Settings(Noise(.1, .1))
        leaf = Node(evaluation=Evaluation(.7))
        tree = Tree((Node(evaluation=Evaluation(.6, (0.,)), actions=(ActionNode(outcomes=((1, 1.),)),)), leaf))
        result = infer_probability_grid_posterior(tree, settings)
        np.testing.assert_allclose([result.states[0].mean, result.states[0].sd],
                                   [result.actions[0][0].mean, result.actions[0][0].sd], atol=1e-14)
        np.testing.assert_allclose([result.states[0].mean, result.states[0].sd],
                                   [result.states[1].mean, result.states[1].sd], atol=1e-14)

    def test_mixed_decision_matches_direct_enumeration(self):
        settings = Settings(Noise(0., .15), logit_gap_scale=0.)
        tree = Tree((Node(evaluation=Evaluation(.60, (0., 0.)),
                          actions=(ActionNode(1), ActionNode(outcomes=((2, .5), (3, .5))))),
                     *(Node(evaluation=Evaluation(v)) for v in (.58, .92, .25))))
        with self.assertRaisesRegex(ValueError, 'chance'):
            infer(tree, settings)
        bins = 16
        grid = (np.arange(bins) + .5) / bins
        entries = [(i, j, (i+j)//2, 1. if (i+j) % 2 == 0 else .5)
                   for i in range(bins) for j in range(bins)]
        entries += [(i, j, (i+j)//2 + 1, .5) for i in range(bins) for j in range(bins) if (i+j) % 2]
        prior = np.zeros(bins)
        for _, _, k, mass in entries:
            prior[k] += mass
        samples, weights = [], []
        for i, j, k, mass in entries:
            for strike in grid:
                a = grid[k]
                gap = abs(a - strike)
                values = np.array([max(a, strike), strike, grid[i], grid[j], a])
                noise = (values[:4] - [.60, .58, .92, .25]) / settings.noise.node_sd
                weight = mass / prior[k] * np.exp(-.5 * (noise @ noise + (gap / settings.gap_sd)**2)) / (1-gap)
                samples.append(values)
                weights.append(weight)
        values = np.asarray(samples)
        means = np.average(values, axis=0, weights=weights)
        sd = np.sqrt(np.average((values - means)**2, axis=0, weights=weights))
        result = infer_probability_grid_posterior(tree, settings, value_bins=bins, keep_distributions=True)
        estimates = (*result.states, result.actions[0][1])
        np.testing.assert_allclose([(e.mean, e.sd) for e in estimates], np.column_stack((means, sd)), atol=1e-12)
        distributions = result.distributions
        np.testing.assert_array_equal(distributions.values, grid)
        masses = np.array([*distributions.states, distributions.actions[0][1]])
        self.assertTrue(np.all(masses >= 0))
        np.testing.assert_allclose(masses.sum(axis=1), 1.)
        np.testing.assert_allclose(masses @ grid, means, atol=1e-12)
        np.testing.assert_allclose(np.sqrt((masses * (grid - means[:, None])**2).sum(axis=1)), sd, atol=1e-12)


if __name__ == '__main__':
    unittest.main()
