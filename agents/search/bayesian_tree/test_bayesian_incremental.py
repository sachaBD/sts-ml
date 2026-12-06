import random
import unittest

from .bayesian_grid import infer_grid_posterior
from .bayesian_incremental import IncrementalTree
from .bayesian_max_backup import Evaluation as E, Noise, Settings


class IncrementalTreeTest(unittest.TestCase):
    def test_growing_a_tree_matches_inference_on_the_whole_tree(self):
        for correlations in ((1., 1.), (0., 1.), (.5, .7)):
            with self.subTest(correlations=correlations):
                rng = random.Random(0)
                settings = Settings(Noise(.4, .4, *correlations))
                tree = IncrementalTree(E(.6), settings, value_bins=48, bias_bins=12)
                open_states, sampled = [0], []
                for _ in range(25):
                    if sampled and rng.random() < .3:
                        action = rng.choice(sampled)
                    else:
                        is_sampled = rng.random() < .4
                        action = tree.add_action(rng.choice(open_states), rng.uniform(-1, 1), sampled=is_sampled)
                        if is_sampled:
                            sampled.append(action)
                    if action in sampled and rng.random() < .25:
                        tree.add_state(action, E(float(rng.random() < .5), exact_terminal=True))
                    else:
                        open_states.append(tree.add_state(action, E(rng.uniform(.3, .8))))
                    expected = infer_grid_posterior(tree.to_tree(), settings, grid=tree.grid)
                    for state, node in enumerate(tree.to_tree().nodes):
                        posterior = tree.posterior(state)
                        self.assertAlmostEqual(posterior.value.mean, expected.states[state].mean, places=10)
                        self.assertAlmostEqual(posterior.value.sd, expected.states[state].sd, places=10)
                        for got, want in zip(posterior.actions.values(), expected.actions[state], strict=True):
                            self.assertAlmostEqual(got.mean, want.mean, places=10)
                            self.assertAlmostEqual(got.sd, want.sd, places=10)


if __name__ == '__main__':
    unittest.main()
