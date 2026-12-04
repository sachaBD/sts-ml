"""An action-conditioned actor and scalar return critic for strategic run decisions."""

import numpy as np
import torch
from torch import nn

from .outcome import OutcomeHeads, soft_policy_loss

WIDTH = 65


class RunPolicy(nn.Module):
    encoding = 'overworld'
    state_features_per_token = WIDTH - 1

    def __init__(self, state_width, hidden=256, layers=8, heads=8, feed_forward=1792, *, deck_tokens=False, outcome_last_floor=None, soft_policy=False):
        super().__init__()
        width = self.state_features_per_token
        self.deck_tokens = deck_tokens
        self.state_width = state_width
        self.state_tokens = (state_width + width - 1) // width
        self.state_numeric = nn.Linear(width, hidden)
        self.state_position = nn.Parameter(torch.zeros(1, self.state_tokens, hidden))
        self.summary = nn.Parameter(torch.zeros(1, 1, hidden))
        self.category = nn.Embedding(96, hidden)
        self.item = nn.Embedding(1024, hidden)
        self.action_numeric = nn.Linear(4, hidden)
        if deck_tokens:
            self.deck_numeric = nn.Linear(4, hidden)
        block = nn.TransformerEncoderLayer(hidden, heads, feed_forward, dropout=0.0, activation='gelu',
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(hidden)
        self.actor = nn.Linear(hidden, 1)
        self.critic = nn.Linear(hidden, 1)
        self.outcome_heads = None if outcome_last_floor is None else OutcomeHeads(hidden, outcome_last_floor)
        self.soft_actor = nn.Linear(hidden, 1) if soft_policy else None
        nn.init.zeros_(self.actor.weight)
        nn.init.zeros_(self.actor.bias)

    def example_tokens(self, batch=2, length=None):
        length = length if length is not None else self.state_tokens + 4
        tokens = torch.zeros(batch, length, WIDTH)
        tokens[:, :self.state_tokens, 0] = 1
        tokens[:, self.state_tokens:, 0] = 2
        tokens[:, -1, 7] = 1
        if self.deck_tokens and length > self.state_tokens + 1:
            tokens[:, self.state_tokens, 0] = 3
        return tokens

    def readout(self, tokens, success_weight=None):
        state = tokens[:, :self.state_tokens, 1:]
        options = tokens[:, self.state_tokens:, :]
        mask = options[..., 0] == 2
        actions = options[..., 1:7]
        preferred = options[..., 7]
        cards = options[..., 0] == 3 if self.deck_tokens else None
        logits, summary, _ = self.features(state, actions, mask, preferred, cards)
        value = (self.critic(summary).squeeze(-1).float() if success_weight is None
                 else self.outcome_heads.utility(summary, success_weight))
        return value, torch.nn.functional.pad(logits, (self.state_tokens, 0))

    def forward(self, state, actions, mask, preferred, deck=None, deck_mask=None, *, training_heads=False):
        width = self.state_features_per_token
        state = torch.nn.functional.pad(state, (0, self.state_tokens * width - state.shape[1]))
        state = state.reshape(len(state), self.state_tokens, width)
        bias = torch.zeros_like(actions[..., 0]).scatter(1, preferred[:, None], 1.)
        deck_count = 0 if deck is None else deck.shape[1]
        cards = None
        if deck is not None:
            cards = torch.nn.functional.pad(deck_mask, (0, actions.shape[1]))
            actions = torch.cat((deck, actions), dim=1)
            mask = torch.nn.functional.pad(mask, (deck_count, 0))
            bias = torch.nn.functional.pad(bias, (deck_count, 0))
        logits, summary, action_hidden = self.features(state, actions, mask, bias, cards)
        value = self.critic(summary).squeeze(-1).float()
        logits = logits[:, deck_count:]
        if not training_heads:
            return logits, value
        soft = None if self.soft_actor is None else self.soft_actor(action_hidden[:, deck_count:]).squeeze(-1).float()
        return logits, value, summary, soft

    def features(self, state, actions, mask, preferred, cards):
        state = self.state_numeric(state) + self.state_position
        item = self.item(actions[..., 1].long())
        action = self.category(actions[..., 0].long()) + item + self.action_numeric(actions[..., 2:])
        if cards is not None:
            deck = item + self.deck_numeric(actions[..., 2:])
            action = torch.where(cards[..., None], deck, action)
        visible = torch.nn.functional.pad(mask if cards is None else mask | cards,
                                          (self.state_tokens + 1, 0), value=True)
        data = torch.cat((self.summary.expand(state.shape[0], -1, -1), state, action), dim=1)
        hidden = self.norm(self.encoder(data, src_key_padding_mask=~visible))
        action_hidden = hidden[:, self.state_tokens + 1:]
        logits = self.actor(action_hidden).squeeze(-1).float() + 3.0 * preferred
        return logits.masked_fill(~mask, -1e8), hidden[:, 0], action_hidden


def batch_options(observations, device):
    states, options, preferred, *decks = zip(*observations)
    actions = np.zeros((len(options), max(map(len, options)), 6), dtype=np.float32)
    mask = np.zeros(actions.shape[:2], dtype=np.bool_)
    for i, rows in enumerate(options):
        actions[i, :len(rows)] = rows
        mask[i, :len(rows)] = True
    batch = (torch.as_tensor(np.asarray(states, dtype=np.float32), device=device),
             torch.as_tensor(actions, device=device), torch.as_tensor(mask, device=device),
             torch.as_tensor(preferred, device=device))
    if not decks:
        return batch
    deck_rows, = decks
    deck = np.zeros((len(deck_rows), max(map(len, deck_rows)), 6), dtype=np.float32)
    deck_mask = np.zeros(deck.shape[:2], dtype=np.bool_)
    for i, cards in enumerate(deck_rows):
        if len(cards):
            deck[i, :len(cards)] = cards
            deck_mask[i, :len(cards)] = True
    return (*batch, torch.as_tensor(deck, device=device), torch.as_tensor(deck_mask, device=device))


def imitation_loss(policy, rows, device):
    observations = [(row['state'], row['actions'], row['preferred']) for row in rows]
    if policy.deck_tokens:
        observations = [(*obs, row['deck']) for obs, row in zip(observations, rows)]
    batch = batch_options(observations, device)
    logits, value, summary, soft = policy(*batch, training_heads=True)
    target = torch.zeros_like(logits)
    for i, row in enumerate(rows):
        target[i, :len(row['actions'])] = torch.as_tensor(row['search_policy'], device=device)
    returns = torch.tensor([row['return'] for row in rows], device=device)
    loss = -(target * logits.log_softmax(-1)).sum(-1).mean() + .5 * (returns - value).square().mean()
    if policy.outcome_heads is not None:
        loss = loss + policy.outcome_heads.loss(summary, [row['value_targets'] for row in rows])
    if soft is not None:
        loss = loss + soft_policy_loss(soft, target, batch[2])
    return loss
