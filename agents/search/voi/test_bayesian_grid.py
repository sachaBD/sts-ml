import unittest

import numpy as np

from .bayesian_grid import infer_probability_grid_posterior
from .bayesian_max_backup import ActionNode, Evaluation, Node, Noise, Settings, Tree, infer, log_likelihood


def infer_grid(tree, settings, **kwargs):
    return infer_probability_grid_posterior(tree, settings, **kwargs).states


def moments(estimates):
    return np.array([(est.mean, est.sd) for est in estimates])


class BayesianGridTest(unittest.TestCase):
    settings = Settings(Noise(.10, .10), tolerance=1e-3)

    def test_matches_reference_at_first_and_nested_forks(self):
        trees = (
            Tree((Node(evaluation=Evaluation(.70, (0,)), actions=(ActionNode(1),)),
                  Node(evaluation=Evaluation(.60, (1, 0)), actions=(ActionNode(2), ActionNode(3))),
                  Node(evaluation=Evaluation(.59)), Node())),
            Tree((Node((1, 2), Evaluation(.65, (.3, 0))), Node((3, 4), Evaluation(.54, (0, .4))),
                  Node(), Node(evaluation=Evaluation(.60)), Node())),
        )
        for tree in trees:
            with self.subTest(tree=tree):
                reference = infer(tree, self.settings)
                self.assertEqual(reference.status, 'converged')
                expected = moments(reference.estimates)
                coarse = moments(infer_grid(tree, self.settings, value_bins=32, bias_bins=32))
                fine = moments(infer_grid(tree, self.settings))
                self.assertLess(np.max(abs(fine - expected)), np.max(abs(coarse - expected)))
                np.testing.assert_allclose(fine, expected, atol=3e-5, rtol=0)

    def test_three_children_match_direct_leaf_grid(self):
        logits = np.array([1., -.3, .5])
        tree = Tree((Node((1, 2, 3), Evaluation(.65, tuple(logits))), Node(evaluation=Evaluation(.52)),
                     Node(), Node(evaluation=Evaluation(.78))))
        with self.assertRaisesRegex(ValueError, 'at most two'):
            infer(tree, self.settings)
        bins = 64
        grid = (np.arange(bins) + .5) / bins
        leaves = np.stack(np.meshgrid(grid, grid, grid, indexing='ij'), axis=-1).reshape(-1, 3)
        max_values = leaves.max(axis=1, keepdims=True)
        gap = max_values - leaves
        # Average the one-sided densities on cell centers that land on ties.
        tied = gap == 0
        prior = np.zeros(len(leaves))
        for winner in range(len(logits)):
            centers = self.settings.logit_gap_scale * (logits[winner] - logits)
            log_density = (-.5 * ((gap - centers) / self.settings.gap_sd)**2 - np.log1p(-gap)).sum(axis=1)
            prior += tied[:, winner] * np.exp(log_density)
        prior /= tied.sum(axis=1)
        weight = prior * np.exp(log_likelihood(tree, leaves, self.settings.noise))
        weight /= weight.sum()
        values = np.column_stack([max_values, leaves])
        mean = weight @ values
        expected = np.column_stack([mean, np.sqrt(weight @ (values - mean)**2)])
        np.testing.assert_allclose(moments(infer_grid(tree, self.settings, value_bins=256)),
                                   expected, atol=3e-4, rtol=0)

    def test_wide_nested_unevaluated_expansion_keeps_existing_posteriors(self):
        base = (Node((1, 2), Evaluation(.65, (.6, -.1))), Node(evaluation=Evaluation(.56)), Node())
        expanded = (*base[:2], Node(tuple(range(3, 19))), *(Node() for _ in range(16)))
        before = moments(infer_grid(Tree(base), self.settings))
        after = moments(infer_grid(Tree(expanded), self.settings))
        np.testing.assert_allclose(after[:3], before, atol=1e-12, rtol=0)
        np.testing.assert_allclose(after[3:], np.broadcast_to(after[3], (16, 2)), atol=1e-12, rtol=0)
        self.assertLess(after[3, 0], after[2, 0])

    def test_no_shared_noise_preserves_forced_move_equality(self):
        tree = Tree((Node((1,), Evaluation(.60, (0,))), Node(evaluation=Evaluation(.50))))
        result = infer_grid(tree, Settings(Noise(0., .10)))
        np.testing.assert_allclose(moments(result), [[.55, .10 / np.sqrt(2)]] * 2, atol=1e-8, rtol=0)


if __name__ == '__main__':
    unittest.main()
