import unittest

import numpy as np

from .estimation import ObservationModel


class ActionSdTests(unittest.TestCase):
    def test_resolving_every_action_is_worth_the_expected_regret(self):
        model = ObservationModel()
        draws = np.random.default_rng(0).standard_normal((400_000, 3))
        for value, anchors in ((.5, (.5, .47, .41)), (.93, (.93, .92, .80))):
            with self.subTest(value=value):
                sd = model.action_sd(value, anchors)
                sampled_gain = (np.asarray(anchors) + sd * draws).max(axis=1).mean() - max(anchors)
                self.assertAlmostEqual(sampled_gain / model.expected_regret(value), 1., delta=.01)


if __name__ == '__main__':
    unittest.main()
