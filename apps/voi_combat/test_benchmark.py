import unittest
from types import SimpleNamespace
from unittest.mock import patch

from agents.combat.search.voi.backup import BackupConfig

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
        self.assertEqual(arm['selector'], 'one_eval')

    def test_stateless_selector_restarts_at_each_real_decision(self):
        start = {'seed': 12}
        root = {'value': .5, 'logits': [0., -.1]}
        probe = {'value': 0., 'chance': False, 'turn': 0, 'slot': 1, 'terminal': True, 'requests': 0}
        result = {'win': True, 'requests': 2, 'gpu_requests': 0, 'capped': False}
        with patch.object(benchmark, 'exchange', side_effect=[root, probe, root, probe, result]) as exchange:
            arm = benchmark.play(None, start, price=0., cap=1)
        first, second = (c.args[1] for c in exchange.call_args_list[1::2])
        self.assertEqual(first, second)
        self.assertEqual(arm['probes'], 2)

    def test_backup_arm_changes_only_final_move_on_the_same_snapshot(self):
        start = {'seed': 12}
        root = {'value': .5, 'logits': [0., -.02]}
        probe = {'value': 0., 'chance': True, 'turn': 0, 'slot': 1, 'terminal': True, 'requests': 0}
        result = {'win': True, 'requests': 1, 'gpu_requests': 0, 'capped': False}
        runs = []
        for use_backup in (False, True):
            with patch.object(benchmark, 'exchange', side_effect=[root, probe, result]) as exchange:
                arm = benchmark.play(None, start, price=0., cap=1,
                                     backup_config=BackupConfig(chance_prior_count=1000.),
                                     use_backup=use_backup)
            runs.append(([c.args[1] for c in exchange.call_args_list], arm))
        (belief, belief_arm), (stateless, stateless_arm) = runs
        self.assertEqual(belief[:-1], stateless[:-1])
        self.assertNotEqual(belief[-1], stateless[-1])
        self.assertEqual(belief_arm['root_value_delta_sum'], stateless_arm['root_value_delta_sum'])
        self.assertEqual(belief_arm['disagreements'], stateless_arm['disagreements'])

    def test_shard_keeps_all_starts_and_operating_points_paired(self):
        args = SimpleNamespace(gpu=False, adaptive_scale=False, scorer=None, bridge='bridge',
                               model='model', cap=2, prices=[0., .001], backup_chance_prior_count=7.)
        starts = [dict(fight_id=str(i), start=dict(encounter=i)) for i in range(3)]
        with patch.object(benchmark.subprocess, 'Popen') as popen, patch.object(benchmark, 'play') as play:
            popen.return_value.__enter__.return_value.wait.return_value = 0
            play.side_effect = lambda proc, start, price, *args, **kwargs: (start, price)
            rows = benchmark.shard((args, starts))
        self.assertEqual([r['fight_id'] for r in rows], [r['fight_id'] for r in starts])
        for row, start in zip(rows, starts):
            self.assertEqual([price for _, price in row['arms']], [None, 0., 0., .001, .001])
            self.assertTrue(all(s == start['start'] for s, _ in row['arms']))

    def test_stateless_report_compares_against_belief_at_the_same_price(self):
        def arm(price, win, requests, **extra):
            return dict(price=price, win=win, requests=requests, probes=0, capped=False, **extra)

        diagnostics = dict(decisions=2, disagreements=1, nested_rolls=0, root_value_delta_sum=.02)
        rows = [dict(fight_id='a', encounter=1, arms=[
            arm(None, True, 3), arm(.002, False, 6, backup='belief', **diagnostics),
            arm(.002, True, 7, backup='stateless', **diagnostics),
        ])]
        _, belief, stateless = summarize(rows)
        self.assertEqual(stateless['win_rate_delta'], stateless['win_rate'] - belief['win_rate'])
        self.assertEqual(stateless['paired_bootstrap_95'], [1., 1.])
        self.assertEqual(stateless['mean_request_delta'], 1.)

    def test_myopia_report_charges_both_runs_at_same_price(self):
        rows = [dict(fight_id='a', encounter=1, arms=[
            dict(price=None, win=False, requests=1, probes=0, capped=False),
            dict(price=.01, selector='correlated', win=True, requests=4, probes=2, capped=False),
            dict(price=.01, selector='chance_lookahead', win=True, requests=5, probes=5, capped=False),
        ])]
        _, _, result = summarize(rows)
        self.assertEqual(result['reference'], 'correlated')
        self.assertEqual(result['mean_probe_delta'], 3)
        self.assertEqual(result['net_win_rate_delta'], -.03)
        self.assertEqual(result['paired_net_bootstrap_95'], [-.03, -.03])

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
