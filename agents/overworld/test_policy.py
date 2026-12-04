import unittest
from types import SimpleNamespace

import torch

from .outcome import soft_policy_loss
from .policy import RunPolicy, imitation_loss


class RunPolicyTest(unittest.TestCase):
    def test_auxiliary_heads_leave_scalar_readout_compatible(self):
        torch.manual_seed(12)
        baseline = RunPolicy(64, hidden=16, layers=1, heads=2, feed_forward=32, deck_tokens=True)
        policy = RunPolicy(64, hidden=16, layers=1, heads=2, feed_forward=32, deck_tokens=True,
                           outcome_last_floor=51, soft_policy=True)
        result = policy.load_state_dict(baseline.state_dict(), strict=False)
        self.assertTrue(all(name.startswith(('outcome_heads.', 'soft_actor.')) for name in result.missing_keys))
        self.assertFalse(result.unexpected_keys)
        tokens = policy.example_tokens()
        value, logits = policy.readout(tokens)
        expected_value, expected_logits = baseline.readout(tokens)
        torch.testing.assert_close(value, expected_value)
        torch.testing.assert_close(logits, expected_logits)
        for weight in (0., 1.):
            utility, actor = policy.readout(tokens, weight)
            self.assertTrue(((0 <= utility) & (utility <= 1)).all())
            torch.testing.assert_close(logits, actor)

    def test_censored_outcome_and_hp_do_not_train_the_value_heads(self):
        policy = RunPolicy(64, hidden=16, layers=1, heads=2, feed_forward=32,
                           outcome_last_floor=51, soft_policy=True)
        target = SimpleNamespace(outcome_class=None, current_floor_hp=None, future_floor_hp=(None,) * 52)
        row = dict(state=[0] * 64, actions=[[0] * 6] * 2, preferred=0, search_policy=[.25, .75],
                   value_targets=target, **{'return': .25})
        imitation_loss(policy, [row], 'cpu').backward()
        for parameter in policy.outcome_heads.parameters():
            self.assertEqual(parameter.grad.count_nonzero().item(), 0)
        self.assertGreater(policy.soft_actor.weight.grad.norm().item(), 0)

    def test_soft_policy_ignores_illegal_actions_and_preserves_fourth_root_odds(self):
        logits = torch.zeros(1, 3, requires_grad=True)
        loss = soft_policy_loss(logits, torch.tensor([[1 / 17, 16 / 17, 10.]]),
                                torch.tensor([[True, True, False]]))
        loss.backward()
        torch.testing.assert_close(logits.grad, torch.tensor([[1 / 6, -1 / 6, 0.]]))


if __name__ == '__main__':
    unittest.main()
