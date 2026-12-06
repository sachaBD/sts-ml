import string
import unittest

import numpy as np
from scipy.special import logit

from .bayesian_grid import infer_grid_posterior
from .bayesian_max_backup import ActionNode, Evaluation as E, Node, Noise, Settings, Tree


def _enumerated_states(tree, settings, axis):
    """State marginals from the full discrete joint, without a shared error."""
    size, letters = len(axis), string.ascii_letters
    below = np.tril(np.ones((size, size)), -1) + .5 * np.eye(size)  # a loser's value, half at the tie
    gap = np.maximum(0., axis[:, None] - axis)
    operands, subscripts = [], []
    for i, node in enumerate(tree.nodes):
        if node.evaluation is not None:
            operands.append(np.exp(-.5 * ((logit(node.evaluation.value) - axis) / settings.noise.node_sd)**2))
            subscripts.append(letters[i])
        successors = [action.children[0] for action in node.actions]
        if len(successors) == 1:
            operands.append(np.eye(size))
        elif successors:
            centers = settings.logit_gap_scale * np.asarray(node.evaluation.logits)
            k = len(successors)
            factor, prior_mass = np.zeros((size,) * (k + 1)), np.zeros(size)
            for winner in range(k):
                term, mass = np.ones((size,) * (k + 1)), np.ones(size)
                for other in range(k):
                    pair = np.eye(size) if other == winner else below * np.exp(
                        -.5 * ((gap - (centers[winner] - centers[other])) / settings.gap_sd)**2)
                    shape = [size] + [1] * k
                    shape[other + 1] = size
                    term = term * pair.reshape(shape)
                    mass = mass if other == winner else mass * pair.sum(axis=1)
                factor += term
                prior_mass += mass
            operands.append(factor / prior_mass.reshape([size] + [1] * k))
        if successors:
            subscripts.append(letters[i] + ''.join(letters[c] for c in successors))
    states = letters[:len(tree.nodes)]
    joint = np.einsum(','.join(subscripts) + '->' + states, *operands, optimize=True)
    joint /= joint.sum()
    return [joint.sum(axis=tuple(a for a in range(len(states)) if a != i)) for i in range(len(states))]


class TranspositionTest(unittest.TestCase):
    def test_shared_states_match_the_enumerated_joint(self):
        settings = Settings(Noise(0., .4))
        cases = {
            'shared subtree': (Node((1, 2), E(.6, (.5, 0.))), Node((3, 4), E(.62, (0., -.5))),
                               Node((3, 5), E(.58, (.3, 0.))), Node((6,), E(.7, (0.,))),
                               Node(evaluation=E(.5)), Node(), Node(evaluation=E(.75))),
            'two actions, one state': (Node((1, 1, 2), E(.6, (1., 1., 0.))), Node(evaluation=E(.7)),
                                       Node(evaluation=E(.55))),
            'overlapping': (Node((1, 2), E(.6, (0., .2))), Node((3, 4), E(.62, (0., -.5))),
                            Node((3, 4), E(.58, (.3, 0.))), Node((5,), E(.7, (0.,))),
                            Node(evaluation=E(.52)), Node(evaluation=E(.66))),
        }
        for name, nodes in cases.items():
            with self.subTest(name):
                tree = Tree(nodes)
                result = infer_grid_posterior(tree, settings, value_bins=10, keep_distributions=True)
                expected = _enumerated_states(tree, settings, np.asarray(result.distributions.log_odds))
                np.testing.assert_allclose(result.distributions.states, expected, atol=1e-12)
        copies = Tree((Node((1, 3, 2), E(.6, (1., 1., 0.))), Node(evaluation=E(.7)), Node(evaluation=E(.55)),
                       Node(evaluation=E(.7))))
        shared = Tree(cases['two actions, one state'])
        self.assertGreater(abs(infer_grid_posterior(copies, settings).states[0].mean
                               - infer_grid_posterior(shared, settings).states[0].mean), 1e-3)

    def test_which_parent_owns_a_shared_state_does_not_matter(self):
        def tree(a_first):
            root = Node((1, 2) if a_first else (2, 1), E(.6, (.5, 0.) if a_first else (0., .5)))
            return Tree((root, Node((3, 4), E(.62, (0., -.5))), Node((3,), E(.58, (0.,))),
                         Node(evaluation=E(.7, (0.,)), actions=(ActionNode(5, 6, sampled=True),)),
                         Node(evaluation=E(.5)), Node(evaluation=E(.8)), Node(evaluation=E(.65))))

        settings = Settings(Noise(.4, .4, chance_correlation=.5))
        first, second = (infer_grid_posterior(tree(a_first), settings, value_bins=64, bias_bins=32)
                         for a_first in (True, False))
        self.assertNotEqual(tree(True).order, tree(False).order)
        for a, b in zip(first.states, second.states):
            self.assertAlmostEqual(a.mean, b.mean, places=12)
            self.assertAlmostEqual(a.sd, b.sd, places=12)
        self.assertAlmostEqual(first.action_world_sd[3][0], second.action_world_sd[3][0], places=12)


if __name__ == '__main__':
    unittest.main()
