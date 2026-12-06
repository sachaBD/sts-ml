import unittest
from dataclasses import replace

from .bayesian_max_backup import ActionNode, Evaluation, Node, Tree


class BayesianTreeTest(unittest.TestCase):
    def test_successor_ids_construct_the_same_actions(self):
        evaluation = Evaluation(.62, (.1, -.4))
        explicit = Node(evaluation=evaluation, actions=(ActionNode(2), ActionNode(1)))
        self.assertEqual(explicit, Node((2, 1), evaluation))
        self.assertEqual(explicit.children, (2, 1))
        self.assertEqual(replace(explicit, evaluation=None).actions, explicit.actions)
        with self.assertRaises(ValueError):
            Node((1,), actions=(ActionNode(2),))

    def test_rejects_invalid_topology_and_evaluations(self):
        invalid = ((), (Node((1,)), Node(evaluation=Evaluation(.5))),
                   (Node((1,), Evaluation(.5)), Node()), (Node((1,)), Node((0,))), (Node(), Node()))
        for nodes in invalid:
            with self.subTest(nodes=nodes), self.assertRaises(ValueError):
                Tree(nodes)


if __name__ == '__main__':
    unittest.main()
