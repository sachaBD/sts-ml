import unittest

from agents.combat.search.voi.table import adaptive_belief

from .explorer import catalog, replay
from .session import Session


class ExplorerTests(unittest.TestCase):
    def test_catalog_shows_starting_deck_only_when_start_matches(self):
        fight = dict(id='test', name='Champ', win=False, decisions=[])
        start = dict(draw=[dict(id=25, upgraded=True), dict(id=25, upgraded=False)])
        row, = catalog([fight], {'test': start})
        self.assertTrue(row['live'])
        self.assertEqual(row['deck'], ['Bash+', 'Bash'])
        missing, = catalog([fight], {'other': start})
        self.assertFalse(missing['live'])
        self.assertEqual(missing['deck'], [])

    def test_frames_match_automatic_session(self):
        seed, budget, price = 4, 10, .001
        session = Session(seed=seed, budget=budget, price=price)
        observation = None
        frames = replay(seed, budget, price)['frames']
        for frame in frames:
            self.assertEqual(frame['state'], session.snapshot())
            self.assertEqual(frame['rows'], session.candidates())
            self.assertEqual(frame['observation'], observation)
            observation = session.step()
            self.assertEqual(frame['selected'], observation['id'] if observation else None)
        self.assertIsNone(observation)
        self.assertEqual(frames, replay(seed, budget, price)['frames'])

    def test_stop_does_not_hide_unaffordable_measurements(self):
        initial, = replay(0, 0, 0)['frames']
        self.assertIsNone(initial['selected'])
        self.assertIsNone(initial['observation'])
        self.assertTrue(initial['rows'])
        self.assertFalse(any(row['affordable'] for row in initial['rows']))

    def test_prior_scale_changes_value_gaps_not_policy_or_uncertainty(self):
        def initial(scale):
            return replay(4, 0, .001, prior_scale=scale, thinking_override=0.)['frames'][0]['state']

        flat, default, wider = map(initial, (0, .03, .06))
        for frame in (flat, wider):
            self.assertEqual(frame['prior'], default['prior'])
            self.assertEqual(frame['covariance'], default['covariance'])
            self.assertEqual(frame['root_value'], default['root_value'])
        for action in flat['actions']:
            self.assertEqual(flat['root_q'][action], flat['root_value'])
            self.assertAlmostEqual(wider['root_q'][action] - flat['root_value'],
                                   2 * (default['root_q'][action] - flat['root_value']))

    def test_zero_initial_sd_cap_and_zero_thinking_eliminates_gain(self):
        frame, = replay(4, 10, 0, initial_sd_cap=0, thinking_override=0.)['frames']
        self.assertTrue(all(sd == 0 for sd in frame['state']['sd'].values()))
        self.assertIsNone(frame['selected'])
        for row in frame['rows']:
            self.assertEqual(row['gain'], 0)

    def test_adaptive_belief_is_opt_in(self):
        fixed = replay(4, 10, 0)['frames']
        mixed = replay(4, 10, 0, belief_factory=adaptive_belief)['frames']
        self.assertEqual(fixed[0]['state']['scales'], [1.])
        self.assertEqual(mixed[0]['state']['scales'], [1., 3.])
        self.assertNotEqual(mixed[-1]['state']['weights'], mixed[0]['state']['weights'])

    def test_shortlist_and_noise_are_effective_parameters(self):
        frame = replay(4, 0, 0, shortlist=2, probe_sd=.12)['frames'][0]
        s = frame['state']
        self.assertEqual(len(s['actions']), 2)
        self.assertEqual(len(frame['rows']), 2)
        self.assertAlmostEqual(frame['rows'][0]['noise_var'], .5 * .12**2)
        only, = replay(4, 10, 0, shortlist=1)['frames']
        self.assertEqual(only['rows'], [])
        self.assertIsNone(only['selected'])


if __name__ == "__main__":
    unittest.main()
