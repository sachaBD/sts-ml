import unittest

import numpy as np
from scipy.special import expit, logit

from .bayesian_grid import infer_grid, infer_grid_posterior
from .bayesian_max_backup import ActionNode, Evaluation, Node, Noise, Settings, Tree


def moments(estimates):
    return np.array([(est.mean, est.sd) for est in estimates])


def shifted(value, shift):
    return float(expit(logit(value) + shift))


class BayesianGridTest(unittest.TestCase):
    settings = Settings(Noise(.40, .40))

    def test_identical_readings_have_the_reading_as_median(self):
        for count in (1, 8):
            for value in (1e-5, .3, .5, .9, 1 - 1e-5):
                with self.subTest(count=count, value=value):
                    chain = [Node((i + 1,), Evaluation(value, (0.,))) for i in range(count - 1)]
                    tree = Tree((*chain, Node(evaluation=Evaluation(value))))
                    posterior = infer_grid_posterior(tree, self.settings, value_bins=257, keep_distributions=True)
                    grid = posterior.distributions
                    for mass in grid.states:
                        median = grid.values[np.searchsorted(np.cumsum(mass), .5)]
                        self.assertAlmostEqual(median, value, delta=1e-12)

    def test_shifting_every_reading_shifts_every_posterior(self):
        def posterior(shift):
            tree = Tree((Node((1, 2, 3), Evaluation(shifted(.60, shift), (.5, 0., -1.))),
                         Node((4, 5), Evaluation(shifted(.55, shift), (0., .3))),
                         Node(evaluation=Evaluation(shifted(.62, shift))), Node(),
                         Node(evaluation=Evaluation(shifted(.40, shift))), Node()))
            return infer_grid_posterior(tree, self.settings, keep_distributions=True).distributions

        base, moved = posterior(0.), posterior(6.)
        np.testing.assert_allclose(np.array(moved.log_odds) - base.log_odds, 6., atol=1e-9, rtol=0)
        np.testing.assert_allclose(moved.states, base.states, atol=1e-9, rtol=0)
        np.testing.assert_allclose(moved.actions[0], base.actions[0], atol=1e-9, rtol=0)

    def test_fork_matches_enumeration(self):
        logits = (.3, 0.)
        tree = Tree((Node((1, 2), Evaluation(.60, logits)), Node(evaluation=Evaluation(.55)), Node()))
        bins = 96
        grid = infer_grid_posterior(tree, self.settings, value_bins=bins, keep_distributions=True).distributions
        theta = np.array(grid.log_odds)
        first, second = np.meshgrid(np.arange(bins), np.arange(bins), indexing='ij')
        parent = np.maximum(first, second)
        # Each loser's gap is Gaussian around its logit-implied center; a tie gives each winner a half cell.
        center = self.settings.logit_gap_scale * (logits[0] - logits[1])
        gap = lambda d, c: np.exp(-.5 * ((d - c) / self.settings.gap_sd)**2)
        prior = (np.where(first > second, gap(theta[first] - theta[second], center), 0.)
                 + np.where(second > first, gap(theta[second] - theta[first], -center), 0.)
                 + np.where(first == second, .5 * gap(0., center) + .5 * gap(0., -center), 0.))
        prior /= np.bincount(parent.ravel(), prior.ravel())[parent]
        # Readings share one Gaussian offset: their errors have covariance node² I + shared² 11ᵀ.
        noise = self.settings.noise
        residual = np.stack([logit(.60) - theta[parent], logit(.55) - theta[first]], axis=-1)
        precision = np.linalg.inv(noise.node_sd**2 * np.eye(2) + noise.shared_sd**2)
        weight = prior * np.exp(-.5 * np.einsum('...i,ij,...j->...', residual, precision, residual))
        weight /= weight.sum()
        values = np.array(grid.values)
        expected = [weight.ravel() @ values[index].ravel() for index in (parent, first, second)]
        estimates = infer_grid(tree, self.settings, value_bins=bins)
        np.testing.assert_allclose([e.mean for e in estimates], expected, atol=1e-8, rtol=0)

    def test_worlds_match_enumeration(self):
        settings = Settings(Noise(0., .40), world_sd=.70)
        readings = (.60, .85, .30)
        tree = Tree((Node(evaluation=Evaluation(readings[0], (0.,)), actions=(ActionNode(1, 2, chance=True),)),
                     *(Node(evaluation=Evaluation(v)) for v in readings[1:])))
        estimates = infer_grid(tree, settings, value_bins=512)
        # Enumerate the location and both worlds; the root's flat prior is over the action's value.
        location = logit(readings[0]) + np.linspace(-12, 12, 401)
        draws = np.linspace(-8, 8, 2001)
        density = np.exp(-.5 * draws**2)
        mean = expit(location[:, None] + settings.world_sd * draws) @ density / density.sum()
        value = logit(mean)
        world = location[:, None] + settings.world_sd * draws
        world_weight = density * np.exp(-.5 * ((logit(readings[1:])[:, None, None] - world) / .40)**2)
        root_weight = np.gradient(value, location) * np.exp(-.5 * ((logit(readings[0]) - value) / .40)**2)
        weight = root_weight * np.prod(world_weight.sum(axis=-1), axis=0)
        world_means = [(world_weight[i] * expit(world)).sum(axis=-1) / world_weight[i].sum(axis=-1) for i in (0, 1)]
        expected = [weight @ mean / weight.sum(), *(weight @ m / weight.sum() for m in world_means)]
        np.testing.assert_allclose([e.mean for e in estimates], expected, atol=2e-5, rtol=0)

    def test_unevaluated_expansion_keeps_existing_posteriors(self):
        base = (Node((1, 2), Evaluation(.65, (.6, -.1))), Node(evaluation=Evaluation(.56)), Node())
        expanded = (*base[:2], Node(tuple(range(3, 19))), *(Node() for _ in range(16)))
        before = moments(infer_grid(Tree(base), self.settings))
        after = moments(infer_grid(Tree(expanded), self.settings))
        np.testing.assert_allclose(after[:3], before, atol=1e-12, rtol=0)
        np.testing.assert_allclose(after[3:], np.broadcast_to(after[3], (16, 2)), atol=1e-12, rtol=0)
        self.assertLess(after[3, 0], after[2, 0])

    def test_requires_an_evaluated_root(self):
        with self.assertRaisesRegex(ValueError, 'evaluated root'):
            infer_grid(Tree((Node((1,)), Node())), self.settings)


if __name__ == '__main__':
    unittest.main()
