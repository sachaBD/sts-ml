import json
import unittest
from unittest.mock import patch

from . import session


class SessionTests(unittest.TestCase):
    def test_session_explores_across_depths_and_tracks_calls(self):
        with patch.object(session, 'Q', wraps=session.Q) as q, patch.object(session, 'S', wraps=session.S) as sim:
            s = session.Session(seed=4, budget=24, price=0)
            self.assertEqual(q.call_count, 1)
            self.assertEqual(sim.call_count, 0)
            depths = []
            while (obs := s.step()) is not None:
                depths.append(obs['depth'])
            snap = s.snapshot()
            self.assertIn(1, depths)
            self.assertIn(2, depths)
            self.assertEqual(snap['q_calls'], q.call_count)
            self.assertEqual(snap['s_calls'], sim.call_count)
            self.assertTrue(all(call.args[0].phase not in ('Resolve', 'Terminal') for call in q.call_args_list))

    def test_stop_preserves_counts_and_prior(self):
        for s in (session.Session(price=1.), session.Session(budget=0)):
            before = s.snapshot()
            self.assertIsNone(s.step())
            self.assertEqual(s.snapshot(), before)
            self.assertEqual(s.grade()['no_search'], s.grade()['search'])

    def test_grade_ignores_changed_response_recommendation_for_same_opener(self):
        s = session.Session(seed=0)
        d = s.decision
        opener = d.best_move()
        before = s.grade()
        step = next(row for row in d.tree.frontier() if row.action_idx == opener)
        s.execute_step(d, step)
        root_edge = d.tree.nodes[0].edges[step.edge_idx]
        child_id, = root_edge.children()
        child = d.tree.nodes[child_id]

        def best_response():
            return max(child.edges, key=lambda e: d.tree.edge_value(e, d.belief.mean, {}))

        greedy = best_response()
        rival = next(e for e in child.edges if e is not greedy)
        d.belief.mean[rival.leaf] = 1.
        self.assertIs(best_response(), rival)
        self.assertEqual(d.best_move(), opener)
        self.assertEqual(s.grade(), before)

    def test_candidates_never_sample_worlds_and_have_unit_cost(self):
        s = session.Session()
        with patch.object(s.game, 'sample', side_effect=AssertionError):
            rows = s.candidates()
        self.assertEqual(len(rows), len(s.snapshot()['actions']))
        self.assertTrue(all(row['cost'] == 1 for row in rows))
        json.dumps([s.snapshot(), rows], allow_nan=False)


if __name__ == "__main__":
    unittest.main()
