import random
import unittest

import numpy as np

from .bayesian_gaussian import infer_gaussian_posterior
from .bayesian_grid import infer_grid_posterior
from .bayesian_max_backup import ActionNode, Evaluation as E, Node, Noise, Settings, Tree


def _random_tree(states, seed, chance=0., links=0):
    """Up to 4 actions per state; a chance action samples more worlds, some of them won or lost.
    Then `links` more deterministic actions, each to an existing state that is not an ancestor."""
    rng = random.Random(seed)
    actions, terminals = {0: []}, set()
    while len(actions) + len(terminals) < states:
        state = rng.choice([s for s in actions if len(actions[s]) < 4 or any(a[1] for a in actions[s])])
        sampled = [a for a in actions[state] if a[1]]
        if len(actions[state]) < 4 and (not sampled or rng.random() < .5):
            action = ([], rng.random() < chance)
            actions[state].append(action)
        else:
            action = rng.choice(sampled)
        child = len(actions) + len(terminals)
        action[0].append(child)
        if action[1] and rng.random() < .2:
            terminals.add(child)
        else:
            actions[child] = []

    def below(state):
        return {state}.union(*(below(c) for children, _ in actions.get(state, ()) for c in children))
    while links:
        state, target = rng.choice(list(actions)), rng.choice(list(actions)[1:])
        if state not in below(target) and len(actions[state]) < 4:
            actions[state].append(([target], False))
            links -= 1
    return Tree(tuple(
        Node(evaluation=E(float(rng.random() < .5), exact_terminal=True)) if i in terminals else
        Node(evaluation=E(rng.uniform(.1, .9), tuple(rng.uniform(-2, 2) for _ in actions[i])),
             actions=tuple(ActionNode(*children, sampled=sampled) for children, sampled in actions[i]))
        for i in range(states)))


class GaussianBackupTest(unittest.TestCase):
    def test_a_chain_is_gaussian_and_matches_the_grid(self):
        tree = Tree((Node((1,), E(.6, (0.,))), Node((2,), E(.7, (0.,))), Node(evaluation=E(.4))))
        for shared_sd in (0., .4):
            settings = Settings(Noise(shared_sd, .4))
            expected = infer_grid_posterior(tree, settings).states
            result = infer_gaussian_posterior(tree, settings, keep_distributions=True)
            for got, want, mass in zip(result.states, expected, result.distributions.states):
                self.assertAlmostEqual(got.mean, want.mean, places=6)
                self.assertAlmostEqual(got.sd, want.sd, places=6)
                self.assertAlmostEqual(np.dot(mass, result.distributions.values), got.mean, places=3)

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

    def test_chance_worlds_and_drift_are_close_to_the_grid(self):
        settings = Settings(Noise(.4, .4, chance_correlation=.5, deterministic_correlation=.7))
        for seed in range(4):
            tree = _random_tree(15, seed, chance=.4)
            expected = infer_grid_posterior(tree, settings, value_bins=513, bias_bins=64)
            got = infer_gaussian_posterior(tree, settings)
            for g, e in zip(got.states, expected.states):
                self.assertAlmostEqual(g.mean, e.mean, delta=5e-3)
            for g, e in zip(got.action_world_sd, expected.action_world_sd):
                for g_sd, e_sd in zip(g, e):
                    self.assertEqual(g_sd is None, e_sd is None)
                    if g_sd is not None:
                        self.assertAlmostEqual(g_sd, e_sd, delta=1e-2)

    def test_transpositions_are_close_to_the_grid(self):
        settings = Settings(Noise(0., .4))
        errors = []
        for seed in range(8):
            tree = _random_tree(10, seed, chance=.4, links=1)
            expected = infer_grid_posterior(tree, settings, value_bins=513, bias_bins=2).states
            got = infer_gaussian_posterior(tree, settings).states
            errors += [abs(g.mean - e.mean) for g, e in zip(got, expected)]
        self.assertLess(np.median(errors), 5e-4)
        self.assertLess(max(errors), 2e-2)

    def test_a_shared_state_matches_the_grid_with_drift(self):
        settings = Settings(Noise(.4, .4, chance_correlation=.5, deterministic_correlation=.7))
        trees = (
            # Two actions reach state 1: when one is best, the other ties it.
            Tree((Node((1, 1, 2), E(.6, (1., 1., 0.))), Node(evaluation=E(.7)), Node(evaluation=E(.55)))),
            # State 2 is a sampled world and also a deterministic successor.
            Tree((Node(evaluation=E(.6, (0., .3)), actions=(ActionNode(1, 2, sampled=True), ActionNode(2))),
                  Node(evaluation=E(.7)), Node(evaluation=E(.5)))),
        )
        for tree in trees:
            expected = infer_grid_posterior(tree, settings, value_bins=513, bias_bins=64)
            got = infer_gaussian_posterior(tree, settings)
            for g, e in zip(got.states, expected.states):
                self.assertAlmostEqual(g.mean, e.mean, delta=1.5e-3)
            for g_row, e_row in zip(got.actions, expected.actions):
                for g, e in zip(g_row, e_row):
                    self.assertAlmostEqual(g.mean, e.mean, delta=1.5e-3)


if __name__ == '__main__':
    unittest.main()
