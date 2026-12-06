import random
import unittest

import numpy as np

from .bayesian_gaussian import infer_gaussian_posterior
from .bayesian_grid import infer_grid_posterior
from .bayesian_max_backup import Evaluation as E, Node, Noise, Settings, Tree


def _random_tree(states, seed):
    rng = random.Random(seed)
    children = {0: []}
    while len(children) < states:
        parent = rng.choice([s for s in children if len(children[s]) < 4])
        children[parent].append(len(children))
        children[len(children)] = []
    return Tree(tuple(Node(tuple(kids), E(rng.uniform(.1, .9), tuple(rng.uniform(-2, 2) for _ in kids)))
                      for kids in children.values()))


class GaussianBackupTest(unittest.TestCase):
    def test_a_chain_is_gaussian_and_matches_the_grid(self):
        tree = Tree((Node((1,), E(.6, (0.,))), Node((2,), E(.7, (0.,))), Node(evaluation=E(.4))))
        for shared_sd in (0., .4):
            settings = Settings(Noise(shared_sd, .4))
            expected = infer_grid_posterior(tree, settings).states
            for got, want in zip(infer_gaussian_posterior(tree, settings).states, expected):
                self.assertAlmostEqual(got.mean, want.mean, places=6)
                self.assertAlmostEqual(got.sd, want.sd, places=6)

    def test_choices_are_close_to_the_grid(self):
        settings = Settings(Noise(.4, .4))
        errors, root_errors = [], []
        for seed in range(6):
            tree = _random_tree(15, seed)
            expected = infer_grid_posterior(tree, settings, value_bins=513, bias_bins=64).states
            got = infer_gaussian_posterior(tree, settings).states
            errors += [abs(g.mean - e.mean) for g, e in zip(got, expected)]
            root_errors.append(abs(got[0].mean - expected[0].mean))
        self.assertLess(np.median(errors), 1e-3)
        self.assertLess(max(root_errors), 1e-2)


if __name__ == '__main__':
    unittest.main()
