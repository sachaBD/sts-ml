import unittest
from unittest.mock import patch

from . import benchmark
from .report import summarize


class CombatBenchmarkTests(unittest.TestCase):
    def test_baseline_commits_network_argmax_without_probes(self):
        start = {'seed': 12}
        root = {'value': .5, 'logits': [-2, 3, 3, 1, 2]}
        result = {'win': True, 'requests': 1, 'gpu_requests': 0, 'capped': False}
        with patch.object(benchmark, 'exchange', side_effect=[root, result]) as exchange:
            arm = benchmark.play(None, start, price=None, cap=12)
        self.assertEqual([call.args[1] for call in exchange.call_args_list], [start, {'play': 1}])
        self.assertEqual(arm['policy'], 'greedy_network')
        self.assertEqual(arm['probes'], 0)

    def test_voi_probe_can_change_the_committed_move(self):
        start = {'seed': 12}
        root = {'value': .5, 'logits': [0., -.1]}
        probe = {'value': 0., 'chance': False, 'turn': 0, 'slot': 1, 'terminal': True, 'requests': 0}
        result = {'win': True, 'requests': 1, 'gpu_requests': 0, 'capped': False}
        with patch.object(benchmark, 'exchange', side_effect=[root, probe, result]) as exchange:
            arm = benchmark.play(None, start, price=0., cap=1)
        self.assertEqual([call.args[1] for call in exchange.call_args_list], [
            start, {'step': {'node': 0, 'action': 0, 'world': 0}}, {'play': 1},
        ])
        self.assertEqual(arm['switches'], 1)
        self.assertEqual(arm['probes'], 1)
        self.assertEqual(arm['probe_requests'], 0)

    def test_report_pairs_within_encounter_and_reports_inference_delta(self):
        def row(fight_id, encounter, baseline_win, voi_win):
            return dict(fight_id=fight_id, encounter=encounter, arms=[
                dict(price=None, win=baseline_win, requests=10, probes=0, capped=False),
                dict(price=.002, win=voi_win, requests=13, probes=5, capped=False),
            ])
        rows = [row('a', 1, True, False), row('b', 1, True, False), row('c', 2, False, True)]
        baseline, voi = summarize(rows)
        self.assertEqual(baseline['win_rate_delta'], 0.)
        self.assertAlmostEqual(voi['win_rate_delta'], -1 / 3)
        self.assertEqual(voi['paired_bootstrap_95'], [-1 / 3, -1 / 3])
        self.assertEqual(voi['mean_request_delta'], 3)
        rows[-1]['arms'].pop()
        with self.assertRaisesRegex(ValueError, 'unpaired'):
            list(summarize(rows))


if __name__ == '__main__':
    unittest.main()
