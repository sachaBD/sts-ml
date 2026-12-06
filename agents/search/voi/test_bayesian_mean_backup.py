import unittest

import numpy as np
from scipy.special import expit, logit
from scipy.stats import cauchy, norm

from .bayesian_grid import infer_grid_posterior
from .bayesian_max_backup import ActionNode, Evaluation, Node, Noise, Settings, Tree
from .bayesian_mean_backup import MeanBackup


class BayesianMeanBackupTest(unittest.TestCase):
    def test_downward_is_adjoint_and_excludes_target_evidence(self):
        outcomes = [np.array([[.4, .2, .1], [.5, .7, .9]]), np.array([[.9, .1, .2], [.2, .7, .8]]),
                    np.array([[.5, .6, .3], [.9, .4, .1]])]
        weights = (.2, .3, .5)
        outside = np.array([[.1, .5, .9], [.7, .5, .1]])
        axis = np.array([-2., -1., 0.])
        backup = MeanBackup(weights, outcomes, log_odds=axis)
        messages = backup.downward(outside)
        for i, message in enumerate(messages):
            np.testing.assert_allclose((outcomes[i] * message).sum(axis=1), (backup.upward * outside).sum(axis=1))
            revised = outcomes.copy()
            revised[i] = np.ones_like(outcomes[i])
            np.testing.assert_allclose(MeanBackup(weights, revised, log_odds=axis).downward(outside)[i], message)
        np.testing.assert_allclose(MeanBackup(weights, [np.ones_like(m) for m in outcomes], log_odds=axis).upward, 1.)

    def test_duplicate_outcomes_and_unit_weight(self):
        self.assertEqual(ActionNode(outcomes=((1, .25), (1, .75))), ActionNode(1))
        with self.assertRaises(ValueError):
            ActionNode(outcomes=((1, .25), (2, .5)))
        settings = Settings(Noise(.1, .1))
        leaf = Node(evaluation=Evaluation(.7))
        tree = Tree((Node(evaluation=Evaluation(.6, (0.,)), actions=(ActionNode(outcomes=((1, 1.),)),)), leaf))
        result = infer_grid_posterior(tree, settings)
        np.testing.assert_allclose([result.states[0].mean, result.states[0].sd],
                                   [result.actions[0][0].mean, result.actions[0][0].sd], atol=1e-14)
        np.testing.assert_allclose([result.states[0].mean, result.states[0].sd],
                                   [result.states[1].mean, result.states[1].sd], atol=1e-14)

    def test_mixed_decision_matches_direct_enumeration(self):
        settings = Settings(Noise(0., .4, miss_prob=.05), logit_gap_scale=0., blunder_prob=.1)
        readings = [.60, .58, .92, .25]
        tree = Tree((Node(evaluation=Evaluation(readings[0], (0., 0.)),
                          actions=(ActionNode(1), ActionNode(outcomes=((2, .5), (3, .5))))),
                     *(Node(evaluation=Evaluation(v)) for v in readings[1:])))
        result = infer_grid_posterior(tree, settings, value_bins=32, keep_distributions=True)
        distributions = result.distributions
        theta = np.asarray(distributions.log_odds)
        values = expit(theta)
        bins = len(values)
        averages = (values[:, None] + values) / 2
        # Barycentric weights on the probability axis, computed independently of the mean operator.
        projection = np.maximum(0, 1 - abs(np.interp(averages, values, np.arange(bins))[..., None] - np.arange(bins)))
        prior = values * (1 - values)
        joint = prior[:, None, None] * prior[None, :, None] * projection
        conditional = joint / joint.sum(axis=(0, 1))

        strike, chance = np.meshgrid(theta, theta, indexing='ij')
        # Gap density: Gaussian, with the blunder share on a half-Cauchy of the same total mass.
        sd, scale, blunder = settings.gap_sd, settings.blunder_scale, settings.blunder_prob
        mass = np.sqrt(2 * np.pi) * sd
        gap = abs(strike - chance)
        gap = (1 - blunder) * np.exp(-.5 * (gap / sd)**2) + blunder * mass * 2 / (np.pi * scale * (1 + (gap / scale)**2))
        # A loser in the bottom cell takes the gap prior's whole tail below that cell's upper edge.
        width = theta[1] - theta[0]
        edge = theta - theta[0] - width / 2
        tail = ((1 - blunder) * mass * (1 - norm.cdf(edge / sd))
                + blunder * mass * (1 - 2 / np.pi * np.arctan(edge / scale))) / width
        gap[1:, 0] = gap[0, 1:] = tail[1:]
        # There are two ways to put the parent at this maximum, with a half weight per tie.
        normalization = 2 * np.tril(gap, -1).sum(axis=1) + np.diag(gap)
        decision = gap / normalization[np.maximum.outer(np.arange(bins), np.arange(bins))]
        parent = np.maximum(strike, chance)
        v0, v1, v2, v3 = logit(readings)
        noise = settings.noise

        def reading(error):
            # Node error: Gaussian, with the miss share on a Cauchy.
            return ((1 - noise.miss_prob) * norm.pdf(error, scale=noise.node_sd)
                    + noise.miss_prob * cauchy.pdf(error, scale=noise.miss_scale))

        likelihood = (reading(parent[:, None, None, :] - v0) * reading(theta[:, None, None, None] - v1)
                      * reading(theta[None, :, None, None] - v2) * reading(theta[None, None, :, None] - v3))
        posterior = conditional[None, ...] * decision[:, None, None, :] * likelihood
        posterior /= posterior.sum()
        masses = [posterior.sum(axis=axes) for axes in ((1, 2, 3), (0, 2, 3), (0, 1, 3), (0, 1, 2))]
        np.testing.assert_allclose(masses[:3], distributions.states[1:], atol=1e-12)
        np.testing.assert_allclose(masses[3], distributions.actions[0][1], atol=1e-12)
        root_mass = np.bincount(np.maximum.outer(np.arange(bins), np.arange(bins)).ravel(),
                                posterior.sum(axis=(1, 2)).ravel(), minlength=bins)
        np.testing.assert_allclose(root_mass, distributions.states[0], atol=1e-12)


if __name__ == '__main__':
    unittest.main()
