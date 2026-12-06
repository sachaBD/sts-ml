import unittest

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logit

from .bayesian_grid import infer_grid_posterior
from .bayesian_max_backup import ActionNode, Evaluation, Node, Noise, Settings, Tree

SPREADS = ((.5, .25), (1., .5), (2., .25))  # (multiple of world_sd, prior weight)
_Z, _W = np.polynomial.hermite_e.hermegauss(64)
_W = _W / _W.sum()


def _world_location(theta, sd):
    target = expit(theta)
    return brentq(lambda m: expit(m + sd * _Z) @ _W - target, theta - 10 * sd - 5, theta + 10 * sd + 5, xtol=1e-12)


def _joint_oracle(readings, shared_sd, node_sd, chance, deterministic, world_sd, grid):
    """Posterior over (root, world 1) log-odds for: root -> chance -> worlds 1 and 2, world 1 -> forced -> leaf.

    Shared errors correlate by the product of the edge correlations on the path between their states.
    World 2's value is integrated analytically.
    """
    r0, r1, r_leaf, r2 = readings
    c, d = chance, deterministic
    errors = shared_sd**2 * np.array([[1, c, c * d, c],             # root
                                      [c, 1, d, c * c],             # world 1
                                      [c * d, d, 1, c * c * d],     # forced leaf
                                      [c, c * c, c * c * d, 1]])    # world 2
    root, world = np.meshgrid(grid, grid, indexing='ij')
    mass = np.zeros_like(root)
    for multiple, prior in SPREADS:
        sd = multiple * world_sd
        location = np.array([_world_location(t, sd) for t in grid])[:, None]
        cov = node_sd**2 * np.eye(4) + errors + np.diag([0, 0, 0, sd**2])
        residual = np.stack(np.broadcast_arrays(r0 - root, r1 - world, r_leaf - world, r2 - location), axis=-1)
        quad = np.einsum('...i,ij,...j->...', residual, np.linalg.inv(cov), residual)
        density = np.exp(-.5 * quad) / np.sqrt(np.linalg.det(cov))
        world_density = np.exp(-.5 * ((world - location) / sd)**2) / sd
        mass += prior * density * world_density
    return mass / mass.sum()


def _moments(weights, log_odds):
    p = expit(log_odds)
    mean = weights @ p
    return mean, np.sqrt(weights @ (p - mean)**2)


class SharedErrorDriftTest(unittest.TestCase):
    def test_shared_error_drifts_by_edge_kind(self):
        values = (.5, .85, .9, .8)
        tree = Tree((Node(evaluation=Evaluation(values[0], (0.,)), actions=(ActionNode(1, 3, sampled=True),)),
                     Node((2,), Evaluation(values[1], (0.,))), Node(evaluation=Evaluation(values[2])),
                     Node(evaluation=Evaluation(values[3]))))
        grid = np.linspace(-8., 10., 721)
        roots = []
        for chance, deterministic in ((1., 1.), (.5, 1.), (0., 1.), (1., .5), (1., 0.)):
            with self.subTest(chance=chance, deterministic=deterministic):
                result = infer_grid_posterior(tree, Settings(Noise(.4, .4, chance, deterministic)))
                joint = _joint_oracle(logit(values), .4, .4, chance, deterministic, 1., grid)
                for node, marginal in ((0, joint.sum(axis=1)), (1, joint.sum(axis=0))):
                    np.testing.assert_allclose((result.states[node].mean, result.states[node].sd),
                                               _moments(marginal, grid), atol=1e-5)
                roots.append(result.states[0].mean)
        self.assertGreater(min(np.diff(sorted(roots))), 1e-3)


if __name__ == '__main__':
    unittest.main()
