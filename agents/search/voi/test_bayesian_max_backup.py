import unittest
from dataclasses import replace
from math import sqrt

import numpy as np

from .bayesian_max_backup import ActionNode, Evaluation, Node, Noise, Settings, Tree, backup_values, infer, log_likelihood


class BayesianMaxBackupTest(unittest.TestCase):
    def estimates(self, nodes, settings=Settings(Noise(.10, .10))):
        result = infer(Tree(tuple(nodes)), settings)
        self.assertEqual(result.status, 'converged', result)
        return np.array([(est.mean, est.sd) for est in result.estimates])

    def test_worked_example(self):
        result = self.estimates((
            Node((1,), Evaluation(.70, (0,))),
            Node((2, 3), Evaluation(.60, (1, 0))),
            Node(evaluation=Evaluation(.59)),
            Node(),
        ), Settings(Noise(.10, .10), tolerance=2e-4))
        expected = ((.640406, .114543), (.640406, .114543), (.616885, .119325), (.473388, .195172))
        np.testing.assert_allclose(result, expected, atol=2e-4, rtol=0)

    def test_swapping_children_and_logits_swaps_their_posteriors(self):
        a = self.estimates((Node((1, 2), Evaluation(.65, (1.5, -.2))), Node(evaluation=Evaluation(.55)), Node()))
        b = self.estimates((Node((1, 2), Evaluation(.65, (-.2, 1.5))), Node(), Node(evaluation=Evaluation(.55))))
        np.testing.assert_allclose(a, b[[0, 2, 1]], atol=1e-3, rtol=0)

    def test_evidence_reaches_root_leaves_and_middle_nodes(self):
        nodes = [Node((1,), Evaluation(.65, (0,))), Node((2, 3), Evaluation(.60, (.4, 0))),
                 Node((4, 5), Evaluation(.57, (0, 0))), Node(), Node(), Node()]
        settings = Settings(Noise(.10, .10), tolerance=1e-3)
        base = self.estimates(nodes, settings)
        nodes[4] = Node(evaluation=Evaluation(.85))
        with_leaf = self.estimates(nodes, settings)
        self.assertGreater(with_leaf[0, 0], base[0, 0] + .01)
        self.assertGreater(with_leaf[2, 0], base[2, 0] + .01)
        nodes[0] = replace(nodes[0], evaluation=Evaluation(.85, (0,)))
        with_root = self.estimates(nodes, settings)
        self.assertGreater(with_root[2, 0], with_leaf[2, 0] + .01)
        self.assertGreater(with_root[4, 0], with_leaf[4, 0] + .01)

    def test_expanding_unevaluated_leaf_preserves_existing_posteriors(self):
        nodes = (Node((1, 2), Evaluation(.63, (1, 0))), Node(evaluation=Evaluation(.57)), Node())
        expanded = (*nodes[:2], Node((3, 4)), Node(), Node())
        settings = Settings(Noise(.10, .10), tolerance=1e-3)
        np.testing.assert_allclose(self.estimates(nodes, settings), self.estimates(expanded, settings)[:3],
                                   atol=2e-3, rtol=0)

    def test_reports_nonconvergence_without_estimates(self):
        tree = Tree((Node(evaluation=Evaluation(.53)),))
        result = infer(tree, Settings(Noise(.005, .005), tolerance=1e-8, max_subdivisions=0))
        self.assertEqual(result.status, 'not_converged')
        self.assertIsNone(result.estimates)

    def test_successor_ids_construct_the_same_actions(self):
        evaluation = Evaluation(.62, (.1, -.4))
        explicit = Node(evaluation=evaluation, actions=(ActionNode(2), ActionNode(1)))
        self.assertEqual(explicit, Node((2, 1), evaluation))
        self.assertEqual(explicit.children, (2, 1))
        self.assertEqual(replace(explicit, evaluation=None).actions, explicit.actions)
        with self.assertRaises(ValueError):
            Node((1,), actions=(ActionNode(2),))

    def test_backups_use_tree_edges_not_storage_order(self):
        tree = Tree((Node((2,)), Node(), Node((3, 1)), Node((4,)), Node()))
        self.assertEqual(tree.leaves, (1, 4))
        for leaves in ((.25, .75), (.75, .25)):
            values = backup_values(tree, leaves)
            self.assertEqual(values[0], values[2])
            self.assertEqual(values[2], max(values[1], values[3]))
            self.assertEqual(values[3], values[4])
            self.assertEqual(tuple(values[[1, 4]]), leaves)

    def test_independent_forced_observations_factorize(self):
        parent, child = Evaluation(.60, (0,)), Evaluation(.50)
        chain = Tree((Node((1,), parent), Node(evaluation=child)))
        parent_only = Tree((Node(evaluation=replace(parent, logits=())),))
        child_only = Tree((Node(evaluation=child),))
        proposed = np.array([[.40], [.50], [.65]])
        noise = Noise(0, .10)
        np.testing.assert_allclose(log_likelihood(chain, proposed, noise),
                                   log_likelihood(parent_only, proposed, noise) +
                                   log_likelihood(child_only, proposed, noise), atol=1e-12, rtol=0)

    def test_matching_forced_observations_sharpen_likelihood(self):
        one = Tree((Node(evaluation=Evaluation(.50)),))
        two = Tree((Node((1,), Evaluation(.50, (0,))), *one.nodes))
        proposed = np.array([[.35], [.50], [.65]])
        for shared_sd in (0, .20):
            single = log_likelihood(one, proposed, Noise(shared_sd, .10))
            pair = log_likelihood(two, proposed, Noise(shared_sd, .10))
            self.assertGreater(pair[1] - pair[2], single[1] - single[2])
            self.assertAlmostEqual(pair[0], pair[2])

    def test_unevaluated_leaf_changes_likelihood_only_through_max(self):
        tree = Tree((Node((1, 2), Evaluation(.60, (0, 0))), Node(evaluation=Evaluation(.60)), Node()))
        for shared_sd in (0, .10):
            a, b, c = log_likelihood(tree, [[.60, .30], [.60, .40], [.60, .80]], Noise(shared_sd, .10))
            self.assertEqual(a, b)
            self.assertGreater(a, c)

    def test_rejects_invalid_topology_and_evaluations(self):
        invalid = ((), (Node((1,)), Node(evaluation=Evaluation(.5))),
                   (Node((1,), Evaluation(.5)), Node()), (Node((1,)), Node((0,))), (Node(), Node()))
        for nodes in invalid:
            with self.subTest(nodes=nodes), self.assertRaises(ValueError):
                Tree(nodes)
        tree = Tree((Node(),))
        for values in ((), (-.25,)):
            with self.assertRaises(ValueError):
                backup_values(tree, values)
        self.assertEqual(log_likelihood(tree, [.5], Noise(.1, .1)), 0)

    def test_backups_are_monotone_on_thirty_two_nodes(self):
        tree = Tree((Node((1,)), *(Node((2 * i, 2 * i + 1)) for i in range(1, 16)), *(Node() for _ in range(16))))
        proposed = np.arange(1, 17) / 17
        before = backup_values(tree, proposed)
        proposed[-1] = 1.
        after = backup_values(tree, proposed)
        self.assertEqual(len(after), 32)
        self.assertTrue(np.all(after >= before))
        self.assertGreater(after[0], before[0])
        self.assertEqual(after[2], before[2])
        self.assertEqual(after[0], after[1])
        self.assertEqual(after[0], proposed.max())

    def test_infers_same_value_throughout_thirty_two_node_forced_chain(self):
        nodes = [Node((i + 1,)) for i in range(31)] + [Node()]
        settings = Settings(Noise(.04, .10))
        prior = self.estimates(nodes, settings)
        np.testing.assert_allclose(prior, np.tile([.5, sqrt(1 / 12)], (32, 1)), atol=1e-12, rtol=0)
        for i in range(8):
            nodes[i] = replace(nodes[i], evaluation=Evaluation(.65, (0,)))
        posterior = self.estimates(nodes, settings)
        np.testing.assert_array_equal(posterior, np.tile(posterior[0], (32, 1)))
        self.assertAlmostEqual(posterior[0, 0], .65, delta=settings.tolerance)
        self.assertLess(posterior[0, 1], prior[0, 1])


if __name__ == '__main__':
    unittest.main()
