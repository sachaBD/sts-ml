"""Invariants of the recipe on a prepared run. nn_play, replay and ONNX export are faked; checkpoints are real."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import torch

from agents.combat.nn.training import learner
from agents.combat.nn.model import ModelSpec
from . import expert_iteration
from .config import load
from .reporting import deck_of
from .run_control import RunControl

EVALUATION = """
[[evaluation.sets]]
name = "validation"
at = [0]
every = 0
fights = "unused"
[evaluation.sets.search]
gumbel_scale = 0.0
rollout_mix = 0.0
particles = 3
sims = 0
"""

CONFIG = """
[run]
id = "test"
worker = "nn_play"
seed_namespace = "test"
iterations = 2

[starts]
fights = "unused"
per_iteration = 5

[search]
sims = 4
gumbel_scale = 1.0
rollout_mix = 0.5
particles = 2

[training]
steps = 1
batch = 4
lr = 0.001
replay_window = 1
max_train_rows = 0
balanced_replay = false
prune_replay = true
device = "cpu"

[model]
kind = "entity"
value = "win"
auxiliary = false
dim = 8
layers = 1
heads = 1
mixed_precision = false
deployments = [{ tokens = 16, batches = [4, 2], lanes = 2 }]
cpu_lanes = 1
cpu_batch = 4

[workers]
actors = 2
slots = 1
gpu_wait_us = 100
timeout_ms = 321
shutdown_timeout_ms = 123
""" + EVALUATION


class ExpertIterationInvariants(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name)
        (self.out / 'inputs').mkdir()
        (self.out / 'config.toml').write_text(CONFIG)
        self.decks = [dict(fight_id=name, start=dict(hp=40, max_hp=80)) for name in 'abc']
        (self.out / 'inputs/starts.json').write_text(json.dumps(self.decks))
        (self.out / 'inputs/evaluation').mkdir()
        (self.out / 'inputs/evaluation/validation.jsonl').write_text(json.dumps(dict(fight_id='t', start={})) + '\n')
        self.plays = []
        fakes = [(expert_iteration, 'play', self.play), (expert_iteration, 'Replay', self.replay),
                 (learner.Learner, 'fit', lambda *a, **k: (.1, .2, .1, 0., 0.)),
                 (learner.Learner, 'score', lambda *a: (.3, .4, .3, 0., 0.)),
                 (expert_iteration.ModelExporter, 'export', self.export)]
        for target, name, fake in fakes:
            patcher = patch.object(target, name, side_effect=fake)
            patcher.start()
            self.addCleanup(patcher.stop)

    def export(self, net, directory):
        (directory / 'network.toml').touch()

    def play(self, binary, models, fights, directory, settings, *, progress):
        results = [dict(fight_id=f['fight_id'], won=i % 2 == 0, capped=False, finished_unix=1.0,
                        sample_range=dict(file='samples-0.bin', begin=i, end=i + 1),
                        searches=4, full_searches=2, network_requests=30, reused_requests=10)
                   for i, f in enumerate(fights)]
        self.plays.append(dict(models=models, directory=directory, search=settings['search'], fights=fights,
                               results=results))
        directory.mkdir(parents=True)
        (directory / 'samples-0.bin').write_bytes(bytes(i % 256 for i in range(len(fights))))
        return results

    def replay(self, *args, **kwargs):
        replay = MagicMock()
        replay.__enter__.return_value = replay
        replay.__len__.return_value = 7
        replay.groups = {'a': []}
        replay.available = replay.selected = replay.drawn = {'a': 1}
        return replay

    def run_loop(self, resume_from=None, config=None):
        """As main(): the run reads OUT/config.toml."""
        if config:
            (self.out / 'config.toml').write_text(config)
        training = self.out / 'training'
        training.mkdir(exist_ok=True)
        control = RunControl(training)
        with control.lock():
            expert_iteration.ExpertIteration(self.out, load((self.out / 'config.toml').read_text()), control).run(resume_from)
        return control

    def self_play(self):
        return [p for p in self.plays if 'test' not in p['directory'].relative_to(self.out / 'training').parts]

    def evaluations(self):
        return [p for p in self.plays if 'test' in p['directory'].relative_to(self.out / 'training').parts]

    def test_each_iteration_plays_the_previous_network(self):
        control = self.run_loop()
        for p in self.self_play():
            it = int(p['directory'].name[4:])
            self.assertEqual(p['models'], control.iteration(it - 1))

    def test_deck_counts_are_every_self_play_result_so_far(self):
        self.run_loop(config=CONFIG.replace('iterations = 2', 'iterations = 1'))
        control = self.run_loop(resume_from=1, config=CONFIG)
        played = {p['directory']: p['results'] for p in self.self_play()}
        expected = {d['fight_id']: dict(fights=0, wins=0) for d in self.decks}
        for it in range(3):
            for r in played.get(control.iteration(it), []):
                expected[deck_of(r['fight_id'])]['fights'] += 1
                expected[deck_of(r['fight_id'])]['wins'] += r['won']
            self.assertEqual(json.loads((control.iteration(it) / 'decks.json').read_text()), expected)

    def test_adaptive_sampling_survives_resume_without_changing_evaluation(self):
        config = CONFIG.replace('per_iteration = 5',
            'per_iteration = 5\nhistory_iterations = 1\nsampling_concentration = 0.5')
        self.run_loop(config=config.replace('iterations = 2', 'iterations = 1'))
        control = self.run_loop(resume_from=1, config=config)
        for p in self.self_play():
            it = int(p['directory'].name[4:])
            artifact = json.loads((control.directory / 'sampling' / f'iter{it:03d}.json').read_text())
            counts = artifact['decks']
            starts = load(config).starts
            expected = starts.draw(self.decks, f'test:{it}', starts.per_iteration,
                                   weights=[counts[d['fight_id']]['probability'] for d in self.decks])
            self.assertEqual(p['fights'], expected)
            self.assertTrue(all(0 <= c['wins'] <= c['attempts'] for c in counts.values()))
            if it == 1:
                self.assertTrue(all(c['attempts'] == 0 for c in counts.values()))
            else:
                self.assertEqual(sum(c['attempts'] for c in counts.values()), starts.per_iteration)
        for p in self.evaluations():
            self.assertEqual(p['fights'], [dict(fight_id='t', start={})])

    def assert_root_choice_by_stage(self, algorithm):
        config = CONFIG
        for section in ('search', 'evaluation.sets.search'):
            begin = config.index(f'[{section}]')
            end = config.find('\n[', begin)
            if end == -1:
                end = len(config)
            config = config[:begin] + f'[{section}]\nalgorithm = "{algorithm}"\n' + config[end:]
        self.run_loop(config=config)
        self.assertEqual({p['search']['root_choice'] for p in self.self_play()}, {'sample'})
        self.assertEqual({p['search']['root_choice'] for p in self.evaluations()}, {'argmax'})

    def test_sift_sieve_samples_in_self_play_and_is_greedy_in_evaluation(self):
        self.assert_root_choice_by_stage('sift-sieve')

    def test_voi_samples_in_self_play_and_is_greedy_in_evaluation(self):
        self.assert_root_choice_by_stage('voi')

    def test_evaluation_keeps_its_mix_while_self_play_decays(self):
        config = (CONFIG.replace('every = 0', 'every = 1')
                  .replace('rollout_mix = 0.5', 'rollout_mix = 0.5\nrollout_mix_decay = 2'))
        self.run_loop(config=config)
        self.assertEqual({p['search']['rollout_mix'] for p in self.evaluations()}, {0})
        mixes = [p['search']['rollout_mix'] for p in self.self_play()]
        self.assertEqual(mixes, sorted(mixes, reverse=True))
        self.assertTrue(mixes[0] > 0 and mixes[-1] == 0)

    def test_sets_keep_their_search_schedule_and_results_separate(self):
        (self.out / 'inputs/evaluation/retention.jsonl').write_bytes(
            (self.out / 'inputs/evaluation/validation.jsonl').read_bytes())
        retention = (EVALUATION.replace('name = "validation"', 'name = "retention"')
                     .replace('sims = 0', 'sims = 12').replace('at = [0]', 'at = [2]'))
        config = CONFIG.replace('every = 0', 'every = 1') + retention
        control = self.run_loop(config=config)
        evaluations = self.evaluations()
        self.assertEqual([(p['directory'].parent.name, p['directory'].name) for p in evaluations],
                         [('iter000', 'validation'), ('iter001', 'validation'),
                          ('iter002', 'validation'), ('iter002', 'retention')])
        self.assertEqual([p['search']['sims'] for p in evaluations], [0, 0, 0, 12])
        self.assertEqual([(r['test'], r['set']) for r in control.history() if 'test' in r],
                         [(0, 'validation'), (1, 'validation'), (2, 'validation'), (2, 'retention')])

    def test_due_sets_with_matching_search_share_one_worker_and_keep_their_own_results(self):
        original = [dict(fight_id='test:deck:validation:0', start={})]
        for name, fights in [('validation', original), ('retention', original * 2)]:
            (self.out / f'inputs/evaluation/{name}.jsonl').write_text(''.join(json.dumps(f) + '\n' for f in fights))
        config = (CONFIG.replace('prune_replay = true', 'prune_replay = false')
                  + EVALUATION.replace('name = "validation"', 'name = "retention"'))
        worker = self.play

        def out_of_order(*args, **kwargs):
            return worker(*args, **kwargs)[::-1]  # simulate arbitrary completion order

        with patch.object(expert_iteration, 'play', side_effect=out_of_order):
            control = self.run_loop(config=config)
        [call] = self.evaluations()
        self.assertEqual(len({f['fight_id'] for f in call['fights']}), 3)
        for name, expected_bytes, wins in [('validation', bytes([0]), 1), ('retention', bytes([2, 1]), 1)]:
            directory = control.directory / 'test/iter000' / name
            rows = [json.loads(line) for line in (directory / 'results.jsonl').read_text().splitlines()]
            self.assertEqual([r['fight_id'] for r in rows], [original[0]['fight_id']] * len(expected_bytes))
            self.assertEqual([r['sample_range']['begin'] for r in rows], list(range(len(rows))))
            self.assertEqual((directory / 'samples-0.bin').read_bytes(), expected_bytes)
            [summary] = [r for r in control.history() if r.get('set') == name]
            self.assertEqual((summary['test'], summary['games'], summary['wins']), (0, len(rows), wins))
        self.assertFalse((call['directory'] / 'samples-0.bin').exists())

    def test_recovery_retries_only_the_uncommitted_set(self):
        (self.out / 'inputs/evaluation/retention.jsonl').write_bytes(
            (self.out / 'inputs/evaluation/validation.jsonl').read_bytes())
        config = CONFIG + EVALUATION.replace('name = "validation"', 'name = "retention"')
        publish = expert_iteration.publish_partition

        def interrupted(directory, *args, **kwargs):
            if directory.name == 'retention':
                directory.mkdir(parents=True)
                (directory / 'results.jsonl').write_text('interrupted')
                raise RuntimeError('interrupted evaluation')
            return publish(directory, *args, **kwargs)

        with patch.object(expert_iteration, 'publish_partition', side_effect=interrupted), \
                self.assertRaisesRegex(RuntimeError, 'interrupted evaluation'):
            self.run_loop(config=config)
        control = self.run_loop(resume_from=0, config=config)
        self.assertEqual([len(p['fights']) for p in self.evaluations()], [2, 1])
        archived = list((control.directory / 'test/iter000').glob('.retention-interrupted-*/results.jsonl'))
        self.assertEqual(len(archived), 1)
        self.assertEqual(archived[0].read_text(), 'interrupted')
        self.assertEqual([(r['test'], r['set']) for r in control.history() if 'test' in r],
                         [(0, 'validation'), (0, 'retention')])

    def test_a_logged_iteration_has_its_checkpoint_and_models(self):
        control = self.run_loop()
        logged = [r['iteration'] for r in control.history() if 'iteration' in r]
        self.assertEqual(logged, [0, 1, 2])
        for it in logged:
            for name in ('model.pt', 'network.toml'):
                self.assertTrue((control.iteration(it) / name).exists(), f'iter{it}/{name}')

    def test_samples_outside_the_replay_window_are_pruned(self):
        control = self.run_loop()
        self.assertEqual([k for k in range(3) if (control.iteration(k) / 'samples-0.bin').exists()], [2])
        self.assertFalse(list((control.directory / 'test').rglob('samples-*.bin')))

    def test_resume_continues_the_same_sequence(self):
        self.run_loop(config=CONFIG.replace('iterations = 2', 'iterations = 1'))
        control = self.run_loop(resume_from=1, config=CONFIG)
        self.assertEqual([r['iteration'] for r in control.history() if 'iteration' in r], [0, 1, 2])

    def test_resume_never_changes_the_experiment(self):
        self.run_loop()
        different = CONFIG.replace('sims = 4', 'sims = 8').replace('iterations = 2', 'iterations = 3')
        with self.assertRaisesRegex(ValueError, r'\[search\]\.sims'):
            self.run_loop(resume_from=2, config=different)

    def test_resume_never_appends_to_a_partial_iteration(self):
        self.run_loop(config=CONFIG.replace('iterations = 2', 'iterations = 1'))
        (self.out / 'training/iter002').mkdir()
        with self.assertRaises(FileExistsError):
            self.run_loop(resume_from=1)

    def test_stop_leaves_only_complete_iterations(self):
        (self.out / 'training').mkdir()
        (self.out / 'training/STOP').touch()
        control = self.run_loop()
        self.assertEqual(sorted(p.name for p in control.directory.glob('iter*')), ['iter000'])
        self.assertEqual(json.loads((control.directory / 'status.json').read_text())['phase'], 'stopped')

    def test_initial_checkpoint_is_iteration_zero(self):
        initial = learner.Learner(ModelSpec('entity', 8, 1, 1, 'win', False), 1e-3, 'cpu', seed=1)
        initial.save(self.out / 'inputs/initial-model.pt')
        control = self.run_loop(config=CONFIG.replace('iterations = 2', 'iterations = 1'))
        saved = torch.load(control.iteration(0) / 'model.pt', weights_only=True)['net']
        for name, value in initial.net.state_dict().items():
            torch.testing.assert_close(saved[name], value)


if __name__ == '__main__':
    unittest.main()
