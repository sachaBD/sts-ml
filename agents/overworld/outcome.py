"""Direct macro value readouts and auxiliary losses."""
import torch
from torch import nn
from torch.nn import functional as F

HP_LIMIT = 100


class OutcomeHeads(nn.Module):
    def __init__(self, hidden, last_floor):
        super().__init__()
        self.last_floor = last_floor
        self.outcome = nn.Linear(hidden, last_floor + 2)
        self.current_hp = nn.Linear(hidden, HP_LIMIT + 1)
        self.future_hp = nn.Linear(hidden, last_floor + 1)
        self.register_buffer('floor_values', torch.arange(last_floor + 2).clamp_max(last_floor) / last_floor,
                             persistent=False)
        self.register_buffer('hp_values', torch.arange(HP_LIMIT + 1) / HP_LIMIT, persistent=False)

    def utility(self, summary, success_weight):
        outcomes = self.outcome(summary).float().softmax(-1)
        hp = self.current_hp(summary).float().softmax(-1) @ self.hp_values
        progress_and_hp = ((outcomes @ self.floor_values) + .1 * hp) / 1.1
        return (1 - success_weight) * progress_and_hp + success_weight * outcomes[:, -1]

    def loss(self, summary, targets):
        device = summary.device

        def labels(values):
            return torch.tensor(values, dtype=torch.long, device=device)

        def categorical(logits, target):
            return F.cross_entropy(logits.float(), target, ignore_index=-1, reduction='sum') / (
                (target >= 0).sum().clamp_min(1))

        def observed(value):
            return -1 if value is None else value

        outcome = labels([observed(t.outcome_class) for t in targets])
        current = labels([observed(t.current_floor_hp) for t in targets]).clamp_max(HP_LIMIT)
        future = labels([[observed(hp) for hp in t.future_floor_hp] for t in targets])
        valid = future >= 0
        error = (self.future_hp(summary).float().sigmoid() - future.clamp(0, HP_LIMIT) / HP_LIMIT).square()
        return (categorical(self.outcome(summary), outcome) + categorical(self.current_hp(summary), current)
                + (error * valid).sum() / valid.sum().clamp_min(1))


def soft_policy_loss(logits, search_target, legal):
    soft = search_target.masked_fill(~legal, 0).pow(.25)
    soft = soft / soft.sum(-1, keepdim=True)
    return -(soft * logits.masked_fill(~legal, -1e8).log_softmax(-1)).sum(-1).mean()
