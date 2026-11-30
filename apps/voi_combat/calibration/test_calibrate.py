import itertools
import unittest

from .replay_calibrate import fit_model


class CalibrationTests(unittest.TestCase):
    def test_fit_separates_sibling_world_and_network_errors(self):
        rows = []
        # Enumerate independent sign draws so the population moments are exact.
        for shared, a, b, w0, w1, w2, w3 in itertools.product((-1, 1), repeat=7):
            actions = []
            for gap, action_error, worlds in ((0, a, (w0, w1)), (-1, b, (w2, w3))):
                grades = []
                for world in worlds:
                    value = (50 + 5 * gap + 4 * shared + 3 * action_error + 6 * world) / 100
                    grades.append(dict(continuation=[value, value], nn=value + .02, terminal=False))
                actions.append(dict(gap=gap, worlds=grades))
            rows.append(dict(fight_id=str(len(rows)), value=.5, actions=actions))
        model, _ = fit_model(rows)
        for key, expected in dict(prior_scale=.05, shared_sd=.04, fixed_action_sd=.03, world_sd=.06,
                                  nn_sd=.02).items():
            self.assertAlmostEqual(model[key], expected)


if __name__ == '__main__':
    unittest.main()
