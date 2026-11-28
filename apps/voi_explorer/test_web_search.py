import json
import unittest
from unittest.mock import patch

from .web_search import deck_start, search


class WebSearchTests(unittest.IsolatedAsyncioTestCase):
    async def test_play_to_next_turn_leaves_that_turn_uncommitted(self):
        roots = [dict(step=i, turn=i // 2) for i in range(4)]
        played = []
        probed = []

        def probes(root, *args, **settings):
            reply = yield dict(step=root['step'])
            return dict(recommended_action=root['step'], actions=[dict(label=reply['move'])] * len(roots))

        async def bridge(raw):
            command = json.loads(raw)
            if 'step' in command:
                probed.append(command['step'])
                return json.dumps(dict(move='A'))
            played.append(command['play'])
            return json.dumps(roots[len(played)])

        config = dict(price=0, budget=4, shortlist=8, probe_sd=.08, prior_scale=.03,
                      initial_sd_cap=.06, uncertainty='fixed')
        with patch('apps.voi_explorer.web_search.inspect', probes):
            root, reply = await search(bridge, roots[0], config, 'turn', 'checkpoint')
        self.assertEqual(root, roots[2])
        self.assertEqual(played, [0, 1])
        self.assertEqual(probed, [0, 1, 2])
        self.assertEqual(reply['played'], ['A', 'A'])

    def test_edit_preserves_large_seeds_and_clears_indices(self):
        deck = [dict(id=1, upgraded=True, misc=0)]
        start = dict(seed=2**63 + 5, potion_rng=dict(seed0=2**63 + 7), deck=[], bottled=[0, -1, -1])
        edited = json.loads(deck_start(json.dumps(start), deck, 3))
        self.assertEqual(edited, dict(start, deck=deck, bottled=[-1] * 3))
        self.assertEqual(json.loads(deck_start(json.dumps(edited), deck, 3)), edited)
        with self.assertRaises(ValueError):
            deck_start(json.dumps(start), [dict(deck[0], id=3)], 3)


if __name__ == '__main__':
    unittest.main()
