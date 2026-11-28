from contextlib import nullcontext
import json
import unittest
from unittest.mock import patch

from .api import inspect_decision
from .web_search import search


class Bridge:
    def __init__(self):
        self.committed = []
        self.probes = []

    def exchange(self, command):
        if 'step' in command:
            self.probes.append(command)
            return dict(value=.8 if command['step']['action'] == 1 else .2, chance=False,
                        turn=0, slot=len(self.probes), key=str(len(self.probes)), terminal=True, requests=0)
        if 'play' in command:
            self.committed.append(command['play'])
        return dict(actions=['Strike', 'Strike', 'Defend'], value=.5, logits=[-.2, -.2, -.4],
                    requests=1, turn=0, step=len(self.committed), combat={'hand': []}, key='123')


class InspectTests(unittest.IsolatedAsyncioTestCase):
    @staticmethod
    def inspect_native(bridge, **options):
        with patch('apps.voi_explorer.api.bridge_process', return_value=nullcontext(None)), \
                patch('apps.voi_explorer.api.exchange', side_effect=lambda _, cmd: bridge.exchange(cmd)):
            return inspect_decision({}, model='checkpoint', settings={'price': 0, 'budget': 2}, **options)

    async def test_browser_and_native_reports_agree_for_same_predictions(self):
        native_bridge = Bridge()
        report = self.inspect_native(native_bridge, detail='full')
        browser_bridge = Bridge()

        async def web_exchange(raw):
            return json.dumps(browser_bridge.exchange(json.loads(raw)))

        root = browser_bridge.exchange({})
        _, web = await search(web_exchange, root, {'price': 0, 'budget': 2}, 'rerun', report['checkpoint'])
        self.assertEqual(native_bridge.committed, [])
        self.assertEqual(browser_bridge.committed, [])
        self.assertEqual(native_bridge.probes, browser_bridge.probes)
        self.assertGreater(len(native_bridge.probes), 0)
        self.assertEqual({k: web[k] for k in report if k != 'backend'},
                         {k: v for k, v in report.items() if k != 'backend'})
        self.assertNotEqual(web['backend'], report['backend'])
        json.dumps(report, allow_nan=False)

    def test_summary_drops_frames_but_not_results_or_probe_budget(self):
        bridge = Bridge()
        summary = self.inspect_native(bridge, moves=[1])
        full_bridge = Bridge()
        full = self.inspect_native(full_bridge, detail='full', moves=[1])
        self.assertNotIn('frames', summary)
        self.assertEqual(summary, {k: v for k, v in full.items() if k != 'frames'})
        self.assertEqual(bridge.probes, full_bridge.probes)
        self.assertEqual(bridge.committed, [1])
        self.assertEqual(len({a['label'] for a in summary['actions']}), len(summary['actions']))
        self.assertEqual(full['frames'][-1]['state']['move'], full['actions'][full['recommended_action']]['label'])

    def test_invalid_prefix_is_not_sent_to_simulator(self):
        bridge = Bridge()
        with self.assertRaisesRegex(ValueError, 'Invalid action ID'):
            self.inspect_native(bridge, moves=[3])
        self.assertFalse(bridge.committed)
