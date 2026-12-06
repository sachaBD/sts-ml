"""Tests for the Bayesian tree explorer request adapter and static packaging."""

from pathlib import Path
import tempfile
import unittest

from .infer import handle_request
from .package_web import package_site


def _settings(**overrides):
    base = {'shared_sd': 0.1, 'node_sd': 0.1, 'logit_gap_scale': 0.1, 'gap_sd': 0.2, 'world_sd': 1.0, 'bins': 128}
    return base | overrides


class ExplorerInferTest(unittest.TestCase):
    def test_world_sd_setting_controls_chance_action_spread(self):
        nodes = [
            {'value': 0.5, 'actions': [[1, 2, 3]], 'sampled': [True], 'logits': [0.0]},
            {'value': 0.2, 'actions': [], 'sampled': [], 'logits': []},
            {'value': 0.5, 'actions': [], 'sampled': [], 'logits': []},
            {'value': 0.8, 'actions': [], 'sampled': [], 'logits': []},
        ]
        default_req = {'nodes': nodes, 'settings': {k: v for k, v in _settings().items() if k != 'world_sd'}}
        narrow = handle_request({'nodes': nodes, 'settings': _settings(world_sd=0.25)})
        default = handle_request(default_req)
        wide = handle_request({'nodes': nodes, 'settings': _settings(world_sd=2.5)})
        for response in (narrow, default, wide):
            self.assertNotIn('error', response)
        self.assertLess(narrow['actions'][0][0]['world_sd'], default['actions'][0][0]['world_sd'])
        self.assertLess(default['actions'][0][0]['world_sd'], wide['actions'][0][0]['world_sd'])

    def test_exact_terminals_run_on_sampled_worlds_and_forced_chains(self):
        sampled = handle_request({
            'nodes': [
                {'value': 0.5, 'actions': [[1, 2]], 'sampled': [True], 'logits': [0.0]},
                {'value': 1.0, 'exact_terminal': True, 'actions': [], 'sampled': [], 'logits': []},
                {'value': 0.0, 'exact_terminal': True, 'actions': [], 'sampled': [], 'logits': []},
            ],
            'settings': _settings(),
        })
        self.assertNotIn('error', sampled)
        self.assertEqual((sampled['estimates'][1]['mean'], sampled['estimates'][1]['sd']), (1.0, 0.0))
        self.assertEqual((sampled['estimates'][2]['mean'], sampled['estimates'][2]['sd']), (0.0, 0.0))

        forced = handle_request({
            'nodes': [
                {'value': 0.4, 'actions': [[1]], 'sampled': [False], 'logits': [0.0]},
                {'value': 1.0, 'exact_terminal': True, 'actions': [], 'sampled': [], 'logits': []},
            ],
            'settings': _settings(),
        })
        self.assertNotIn('error', forced)
        self.assertEqual((forced['estimates'][0]['mean'], forced['estimates'][0]['sd']), (1.0, 0.0))

    def test_package_site_stages_explorer_assets(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'site'
            versioned = package_site(out)
            html = (out / 'index.html').read_text()
            self.assertIn(f'{versioned}/web.js', html)
            self.assertIn('id="world_sd"', html)
            self.assertIn('id="edit-terminal"', html)
            self.assertIn('id="edit-label"', html)


if __name__ == '__main__':
    unittest.main()
