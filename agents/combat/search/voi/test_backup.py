import unittest

from .backup import BackupConfig, estimate_tree
from .table import DecisionTable


def decision(*, value=.5, logits=(1., 0.), **config):
    return DecisionTable(dict(value=value, logits=logits), **config)


def probe(table, action=0, node=0, **result):
    step = next(s for s in table.tree.frontier() if s.node_id == node and s.action_idx == action)
    table.observe_step(step, **result)


class BackupTests(unittest.TestCase):
    def test_unexpanded_actions_preserve_network_value_and_rank(self):
        table = decision(value=.12, logits=(1., -2., 2., -100.))
        result = estimate_tree(table.tree)
        self.assertEqual(result.nodes[0].value, table.tree.nodes[0].value)
        self.assertEqual(result.root_values, tuple(sorted(result.root_values, reverse=True)))
        self.assertTrue(all(0 <= q <= 1 for q in result.root_values))

    def test_exact_deterministic_outcome_replaces_prior_through_a_chain(self):
        for value in (0., 1.):
            with self.subTest(value=value):
                table = decision(logits=(0.,))
                before = estimate_tree(table.tree)
                probe(table, value=.7, chance=False, actions=('only',), logits=(0.,))
                probe(table, node=1, value=value, chance=False, terminal=True)
                after = estimate_tree(table.tree)
                self.assertTrue(table.tree.nodes[1].edges[0].exact)
                self.assertTrue(all(n.value == value for n in after.nodes))
                self.assertNotEqual(after.root_values, before.root_values)
                self.assertEqual(after, estimate_tree(table.clone().tree))

    def test_cycle_is_a_bootstrap_not_an_exact_outcome(self):
        for bound in (False, True):
            with self.subTest(bound=bound):
                table = decision(state_key='root')
                # Cycle within a bound world for the stochastic case.
                if bound:
                    probe(table, value=.61, chance=True, state_key='child',
                          logits=(0.,), actions=('loop',))
                    node, key = 1, 'child'
                else:
                    node, key = 0, 'root'
                probe(table, node=node, value=.61, chance=False, state_key=key,
                      logits=(0.,), actions=('loop',))
                edge = table.tree.nodes[node].edges[0]
                self.assertFalse(edge.exact)
                self.assertIsNone(edge.child)
                self.assertEqual(estimate_tree(table.tree).nodes[node].action_values[0], .61)

    def test_sample_without_a_continuation_preserves_its_raw_bootstrap(self):
        table = decision(value=.5)
        probe(table, value=.7, chance=True)
        sample = table.tree.nodes[0].edges[0].samples[0]
        self.assertFalse(sample.exact)
        self.assertIsNone(sample.child)
        self.assertAlmostEqual(sample.value, .7)
        self.assertGreater(estimate_tree(table.tree).root_values[0], .5)

    def test_shared_continuation_is_independent_of_discovery_order(self):
        def run(order):
            table = decision(logits=(1., .8, -1.))
            for action in order:
                probe(table, action, value=.51, chance=False, state_key='shared',
                      actions=('x', 'y'), logits=(1., 0.))
            probe(table, node=1, value=0., terminal=True, chance=False)
            self.assertEqual(table.tree.nodes[1].parents, {0})
            result = estimate_tree(table.tree)
            self.assertEqual(result.root_values[0], result.root_values[2])
            self.assertEqual(result.root_values[0], result.nodes[1].value)
            return result

        self.assertEqual(run((0, 2)), run((2, 0)))

    def test_chance_shrinkage_depends_on_evidence_not_budget(self):
        def run(cap, outcomes):
            table = decision(value=.5, max_worlds=cap)
            for result in outcomes:
                probe(table, value=result, terminal=True, chance=True)
            self.assertTrue(all(s.exact for s in table.tree.nodes[0].edges[0].samples.values()))
            return estimate_tree(table.tree, BackupConfig(chance_prior_count=4.)).root_values[0]

        loss, win = run(1, (0.,)), run(1, (1.,))
        self.assertLess(0., loss)
        self.assertLess(loss, .5)
        self.assertLess(.5, win)
        self.assertLess(win, 1.)
        self.assertEqual(loss, run(99, (0.,)))
        self.assertLess(win - .5, 1. - win)
        self.assertEqual(run(2, (1., 0.)), run(99, (0., 1.)))
        self.assertGreater(run(2, (1., 1.)), win)

    def test_before_the_roll_choose_one_root_action_across_worlds(self):
        table = decision(value=.4, logits=(0., 0.), max_worlds=2)
        for action, outcomes in enumerate(((1., 0.), (0., 1.))):
            for value in outcomes:
                probe(table, action, value=value, terminal=True, chance=True)
        estimate = estimate_tree(table.tree)
        self.assertEqual(estimate.root_values[0], estimate.root_values[1])
        self.assertLessEqual(estimate.nodes[0].value, .5)

    def test_nested_roll_is_recorded_separately_from_deterministic_transition(self):
        table = decision()
        probe(table, value=.5, chance=True, actions=('roll', 'deterministic'), logits=(1., 0.))
        probe(table, node=1, value=1., chance=True, terminal=True)
        probe(table, action=1, node=1, value=0., chance=False, terminal=True)
        roll, deterministic = table.tree.nodes[1].edges
        self.assertTrue(roll.sampled_in_bound_world)
        self.assertFalse(deterministic.sampled_in_bound_world)


if __name__ == '__main__':
    unittest.main()
