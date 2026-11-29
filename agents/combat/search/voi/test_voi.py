import tempfile
import unittest
from itertools import product
from pathlib import Path

import numpy as np

from .scorer import (
    CONT_FEATURE_NAMES, DEFAULT_SCORER, IMM_FEATURE_NAMES, RowScorer,
    extract_row_features, fit_ridge_head, thinking_window_gain,
)
from .table import Belief, DecisionTable, Measurement, adaptive_belief, node_priors, prior_action_sd
from .tree import envelope_at, root_flip_probability


class VoiTests(unittest.TestCase):
    def test_live_envelopes_match_contingent_policy_enumeration(self):
        table = DecisionTable({'value': .5, 'logits': [1., 0.], 'actions': ['EndTurn', 'Wait']},
                              max_worlds=2)
        for kind in ('expand', 'sample'):
            step = next(s for s in table.tree.frontier() if s.kind == kind and s.action_idx == 0)
            table.observe_step(step, value=.5, chance=True, actions=['Strike', 'Defend'], logits=[1., 0.])

        means = table.belief.mean.copy()
        shifts = np.zeros_like(means)
        world_lines = (((.8, -.2), (.2, .4)), ((.2, -.4), (.8, .2)))
        # The oracle enumerates one action per observed world, not one action for both.
        for node, outcomes in zip(table.tree.nodes[1:], world_lines, strict=True):
            for edge, (mean, shift) in zip(node.edges, outcomes, strict=True):
                means[edge.leaf], shifts[edge.leaf] = mean, shift
        end_turn, wait = table.tree.root_envelopes(means, shifts)
        for z in np.linspace(-4., 4., 41):
            expected = max(sum(mean + z * shift for mean, shift in plan) / 2
                           for plan in product(*world_lines))
            self.assertAlmostEqual(envelope_at(end_turn, z), expected, places=12)
            self.assertAlmostEqual(envelope_at(wait, z), means[1], places=12)

    def test_bounded_child_variance_never_grows_with_depth_and_keeps_sibling_correlation(self):
        b = Belief([.5], [[.06**2]])
        parent = 0
        for _ in range(6):
            c1 = b.spawn_bounded_child(parent, 0., .05**2, state_correlation=.75)
            c2 = b.spawn_bounded_child(parent, -.01, .05**2, state_correlation=.75)
            self.assertAlmostEqual(b.cov[c1, c1], .05**2, places=12)
            self.assertAlmostEqual(b.cov[c2, c2], .05**2, places=12)
            self.assertAlmostEqual(b.cov[c1, c2] / .05**2, .75, places=12)
            eigvals = np.linalg.eigvalsh(b.cov)
            self.assertGreaterEqual(float(eigvals.min()), -1e-14)
            parent = c1

        table = DecisionTable({'value': .22, 'logits': [1.0, .6], 'actions': ['Bomb', 'Apparition']})
        s_bomb = next(s for s in table.tree.frontier() if s.path == 'Bomb')
        table.observe_step(s_bomb, value=.28, chance=False, actions=['Apparition', 'Clothesline'], logits=[1.0, .8])
        s_app = next(s for s in table.tree.frontier() if s.path == 'Apparition')
        table.observe_step(s_app, value=.23, chance=False, actions=['Bomb', 'Apparition'], logits=[1.0, .5])
        rows = table.candidates(0., 10)
        verify_leader = next(r for r in rows if r['label'] == 'Bomb → Apparition')
        self.assertGreater(verify_leader['voi_1'], .002)

    def test_deterministic_child_inside_bound_world_is_not_shrunk_by_chance_outcomes(self):
        table = DecisionTable({'value': .30, 'logits': [1.0, .0], 'actions': ['EndTurn', 'Wait']})
        s_w1 = next(s for s in table.tree.frontier() if s.path == 'EndTurn')
        table.observe_step(s_w1, value=.30, chance=True, turn=1,
                           actions=['LethalStrike', 'Defend'], logits=[1.0, .0])
        w1_node = table.tree.nodes[1]
        self.assertEqual(w1_node.world, 0)
        s_lethal = next(s for s in table.tree.frontier() if 'LethalStrike' in s.path)
        # Deterministic lethal inside already-bound world W1 must NOT be shrunk 7/8 toward 0.30!
        table.observe_step(s_lethal, value=1.0, chance=False, turn=1, terminal=True)
        w1_edge = w1_node.edges[0]
        self.assertFalse(w1_edge.chance)
        self.assertAlmostEqual(table.tree.edge_value(w1_edge, table.belief.mean), 1.0, places=5)
        # Root EndTurn has 1/8 on W1 (now 1.0) and 7/8 on prior (slightly lifted by epistemic correlation).
        self.assertGreater(table.root_values()[0], (7. * .30 + 1.0) / 8.)

    def test_transposition_merges_nodes_memoizes_dag_and_cancels_shared_voi(self):
        table = DecisionTable({'value': .22, 'logits': [1.0, .9], 'actions': ['Bomb', 'Apparition'], 'key': 'root'})
        s1 = next(s for s in table.tree.frontier() if s.path == 'Bomb')
        table.observe_step(s1, value=.28, chance=False, state_key='after_bomb',
                           actions=['Apparition'], logits=[1.0])
        s2 = next(s for s in table.tree.frontier() if s.path == 'Apparition')
        table.observe_step(s2, value=.23, chance=False, state_key='after_app',
                           actions=['Bomb'], logits=[1.0])
        s_ab = next(s for s in table.tree.frontier() if s.path == 'Apparition → Bomb')
        table.observe_step(s_ab, value=.20, chance=False, state_key='both_played',
                           actions=['Clothesline', 'End turn'], logits=[1.0, .5])
        s_ba = next(s for s in table.tree.frontier() if s.path == 'Bomb → Apparition')
        table.observe_step(s_ba, value=.20, chance=False, state_key='both_played',
                           actions=['Clothesline', 'End turn'], logits=[1.0, .5])
        qs = table.root_values()
        self.assertAlmostEqual(qs[0], qs[1], places=12)
        rows = table.candidates(0., 10)
        shared_child = next(r for r in rows if 'Clothesline' in r['label'])
        self.assertAlmostEqual(shared_child['voi_1'], 0., places=12)
        # Ancestor deduplication and root reach cover both merged parents once.
        shared_nid = shared_child['node_id']
        self.assertEqual(len(table.tree.ancestors(shared_nid)), len(set(table.tree.ancestors(shared_nid))))
        self.assertEqual(table.tree.root_reach(shared_nid), (0, 1))

    def test_deterministic_transposition_is_independent_of_discovery_order(self):
        def replay(first, second):
            table = DecisionTable(dict(value=.5, logits=[1., .8, -1.], actions=['A', 'B', 'C']),
                                  belief_factory=adaptive_belief)

            def reveal(action):
                step = next(s for s in table.tree.frontier() if s.node_id == 0 and s.action_idx == action)
                table.observe_step(step, value=.51, chance=False, state_key='shared',
                                   actions=['x', 'y'], logits=[1., 0.])

            reveal(first)
            before = table.belief.clone()
            reveal(second)
            return table, before

        forward, forward_before = replay(0, 2)
        reverse, reverse_before = replay(2, 0)
        np.testing.assert_allclose(forward.root_values(), reverse.root_values())
        self.assertEqual(forward.best_move(), reverse.best_move())
        x = [next(s for s in table.tree.frontier() if s.node_id != 0 and s.action_idx == 0)
             for table in (forward, reverse)]
        for table, before in ((forward, forward_before), (reverse, reverse_before)):
            for attr in ('mean', 'cov', 'log_weights'):
                np.testing.assert_array_equal(getattr(table.belief, attr), getattr(before, attr))
        for a, b in zip(forward.step_prediction(x[0]), reverse.step_prediction(x[1])):
            np.testing.assert_allclose(a, b)
        for table, step in zip((forward, reverse), x):
            table.observe_step(step, value=.3, chance=False, terminal=True)
        np.testing.assert_allclose(forward.root_values(), reverse.root_values())
        self.assertEqual(forward.best_move(), reverse.best_move())

    def test_single_parent_keyed_child_keeps_sibling_updates_local(self):
        table = DecisionTable(dict(value=.5, logits=[1., .8], actions=['A', 'B']))
        a, b = table.tree.frontier()
        untouched = table.step_prediction(b)
        value = .65
        table.observe_step(a, value=value, chance=False, state_key='after_A',
                           actions=['x', 'y'], logits=[1., 0.])
        self.assertAlmostEqual(table.root_values()[0], value)
        x, y, b = table.tree.frontier()
        y_before = table.step_prediction(y)[0]
        table.observe_step(x, value=.9, chance=False, terminal=True)
        self.assertGreater(table.step_prediction(y)[0], y_before)
        after = table.step_prediction(b)
        np.testing.assert_array_equal(after[:2], untouched[:2])
        self.assertAlmostEqual(table.root_values()[0], .9)

    def test_chance_samples_link_only_within_the_same_world_and_clone_independently(self):
        table = DecisionTable({'value': .5, 'logits': [1., 0.], 'actions': ['Roll', 'Reroll']})

        def observe(d, action, world):
            step = next(s for s in d.tree.frontier() if s.node_id == 0
                        and s.action_idx == action and s.world == world)
            d.observe_step(step, value=.5, chance=True, state_key='same-observation',
                           actions=['Strike'], logits=[1.])

        observe(table, 0, 0)
        observe(table, 1, 0)
        roll, reroll = table.tree.nodes[0].edges
        self.assertEqual(roll.samples[0].child, reroll.samples[0].child)

        fork = table.clone()
        before = table.root_values()
        observe(fork, 0, 1)
        fork_roll = fork.tree.nodes[0].edges[0]
        self.assertNotEqual(fork_roll.samples[0].child, fork_roll.samples[1].child)
        self.assertNotIn(1, roll.samples)
        np.testing.assert_array_equal(table.root_values(), before)

    def test_chance_roll_on_one_branch_does_not_leak_world_offset_into_public_branch(self):
        table = DecisionTable({'value': .5, 'logits': [1.0, .8], 'actions': ['PublicMove', 'RandomPotion']})
        before = next(r for r in table.candidates(0., 10) if r['label'] == 'PublicMove')['predicted']
        s_pot = next(s for s in table.tree.frontier() if s.path == 'RandomPotion')
        table.observe_step(s_pot, value=.10, chance=True, terminal=True)
        after = next(r for r in table.candidates(0., 9) if r['label'] == 'PublicMove')['predicted']
        self.assertAlmostEqual(before, after, places=12)

    def test_stationary_node_priors_preserve_bellman_value_and_excluded_mass(self):
        order, short_pi, _, adv, sd, excluded = node_priors(
            .42, [2.0, 1.0, .5, -1.0], shortlist=2, prior_scale=.03, sd_cap=.06)
        self.assertEqual(list(order), [0, 1])
        self.assertEqual(adv[0], 0.)
        self.assertAlmostEqual(float((.42 + adv).max()), .42, places=12)
        self.assertAlmostEqual(float(short_pi.sum()) + excluded, 1., places=12)
        self.assertGreater(excluded, .10)
        # Stationary nonterminal epistemic floor stays positive near v=0 and v=1, zero when sd_cap=0.
        self.assertGreaterEqual(prior_action_sd(.005, .06), .015)
        self.assertEqual(prior_action_sd(.50, 0.), 0.)

    def test_chance_backup_shrinks_toward_prior_until_all_worlds_are_sampled(self):
        table = DecisionTable({'value': .30, 'logits': [1.0, .0], 'actions': ['Steady', 'Potion']},
                              prior_scale=.08)
        s_steady = next(s for s in table.tree.frontier() if s.path == 'Steady')
        table.observe_step(s_steady, value=.30, chance=False, terminal=True)
        s_pot1 = next(s for s in table.tree.frontier() if s.path == 'Potion')
        table.observe_step(s_pot1, value=.751, chance=True, actions=['PickPower', 'Skip'], logits=[1.0, -1.0])
        qs_1 = table.root_values()
        self.assertAlmostEqual(qs_1[1], (7. * .22 + .751) / 8., places=12)
        self.assertLess(qs_1[1], qs_1[0])
        w2_row = next(r for r in table.candidates(0., 10) if r['label'] == 'Potion [W2]')
        self.assertGreater(w2_row['voi_1'], .002)

        rolls = [.751, .15, .20, .10, .40, .30, .25, .649]
        for w_val in rolls[1:]:
            step = next(s for s in table.tree.frontier() if s.kind == 'sample')
            table.observe_step(step, value=w_val, chance=True, terminal=(w_val < .25),
                               actions=(() if w_val < .25 else ['PickPower', 'Skip']),
                               logits=(() if w_val < .25 else [1.0, -1.0]))
        qs_8 = table.root_values()
        self.assertAlmostEqual(qs_8[1], sum(rolls) / 8., places=12)
        eigvals = np.linalg.eigvalsh(table.belief.cov)
        self.assertGreaterEqual(float(eigvals.min()), -1e-14)

    def test_row_scorer_invariants_b1_zero_continuation_stop_boundary_and_serialization(self):
        rng = np.random.default_rng(42)
        x_imm = rng.normal(size=(64, len(IMM_FEATURE_NAMES)))
        y_imm = .002 + .005 * x_imm[:, 0]
        x_cont = rng.normal(size=(64, len(CONT_FEATURE_NAMES)))
        y_cont = .010 + .008 * x_cont[:, 3]
        scorer = RowScorer(
            imm_head=fit_ridge_head(x_imm, y_imm, alpha=.1),
            cont_head=fit_ridge_head(x_cont, y_cont, alpha=.1),
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'scorer.json'
            scorer.save(path)
            loaded = RowScorer.load(path)

        table = DecisionTable(
            {'value': .35, 'logits': [2.0, .2, -.5], 'actions': ['Safe', 'Setup', 'Pass'],
             'thinking': (.001, .04, .08, .10)},
            scorer=loaded,
        )
        # At B = 1, r_cont MUST be identically 0.0 for every row.
        rows_b1 = table.candidates(price=.001, remaining=1)
        self.assertTrue(all(r['r_cont'] == 0. for r in rows_b1))
        for r in rows_b1:
            self.assertAlmostEqual(r['score'], r['net_1'] + r['r_imm'], places=12)

        # At B > 1, r_cont activates; when price exceeds all scores, select() returns None (STOP == 0).
        rows_b6 = table.candidates(price=.001, remaining=6)
        self.assertTrue(any(r['r_cont'] != 0. for r in rows_b6))
        self.assertIsNone(table.select(price=1.0, remaining=6))

        # Unweighted DEFAULT_SCORER reduces identically to analytical voi_1 - lambda.
        cold_table = table.clone(scorer=DEFAULT_SCORER)
        for r in cold_table.candidates(price=.001, remaining=6):
            self.assertEqual(r['r_imm'], 0.)
            self.assertEqual(r['r_cont'], 0.)
            self.assertAlmostEqual(r['score'], r['voi_1'] - .001, places=12)

        # Windowed ThinkingHead interpolation vanishes at 0 budget and clamps past 160.
        self.assertEqual(thinking_window_gain((.01, .03, .05, .06), spent=4, extra_budget=0), 0.)
        self.assertEqual(thinking_window_gain((.01, .03, .05, .06), spent=160, extra_budget=20), 0.)
        # Flip probability is 0.5 when two equal-intercept root lines have unequal slopes.
        h0 = [(-np.inf, 0., .5)]
        h1 = [(-np.inf, .1, .5)]
        self.assertAlmostEqual(root_flip_probability([h0, h1]), .5, places=12)


if __name__ == '__main__':
    unittest.main()
