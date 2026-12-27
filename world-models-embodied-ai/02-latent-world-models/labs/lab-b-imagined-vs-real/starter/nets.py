"""Provided. Small networks that train several independent members at once.

Every tensor has a leading member dimension: [members, batch, features]. Members share
nothing: each has its own weights, data and policy. They are repeated runs, one per seed.
"""
from __future__ import annotations

import torch

from arena import MOVES


class Net:
    """Two hidden layers of 32 units per member, with the activation x / (1 + |x|)."""

    def __init__(self, members: int, inputs: int, outputs: int, gen, last: float = 1.0):
        sizes = [inputs, 32, 32, outputs]
        self.params = []
        for i, (a, b) in enumerate(zip(sizes, sizes[1:])):
            scale = (last if i == 2 else 1.0) / a ** 0.5
            self.params += [(torch.randn(members, a, b, generator=gen) * scale).requires_grad_(),
                            torch.zeros(members, 1, b, requires_grad=True)]

    def __call__(self, x):
        for i in range(0, 6, 2):
            x = x @ self.params[i] + self.params[i + 1]
            x = x / (1 + x.abs()) if i < 4 else x
        return x


class WorldModel:
    """Predicts (next state, reward). It works directly on the 2-D state, which plays the
    role of the latent: there is no representation error here, only dynamics and reward error."""

    def __init__(self, members: int, gen):
        self.change, self.reward = Net(members, 7, 2, gen, 0.1), Net(members, 2, 1, gen, 0.1)
        self.params = self.change.params + self.reward.params
        self.extra_reward = None          # optional function state -> reward added to the head's output

    def step(self, state, action):
        one_hot = torch.nn.functional.one_hot(action, len(MOVES)).float()
        nxt = state + self.change(torch.cat([state, one_hot], -1))
        reward = self.reward(nxt).squeeze(-1)
        return nxt, reward if self.extra_reward is None else reward + self.extra_reward(nxt)

    def loss(self, state, action, nxt, reward):
        """Summed over members, so each member gets exactly its own gradient."""
        one_hot = torch.nn.functional.one_hot(action, len(MOVES)).float()
        change = self.change(torch.cat([state, one_hot], -1))
        return (100 * ((change - (nxt - state)) ** 2).sum(-1)
                + (self.reward(nxt).squeeze(-1) - reward) ** 2).mean(1).sum()


class Policy:
    def __init__(self, members: int, gen):
        self.net = Net(members, 2, len(MOVES), gen, 0.01)
        self.params = self.net.params

    def log_probs(self, state):
        return self.net(state).log_softmax(-1)

    def act(self, state, gen=None):
        """A sampled action, or the most likely action when gen is None."""
        logp = self.log_probs(state)
        if gen is None:
            return logp.argmax(-1)
        u = torch.rand(logp.shape, generator=gen).clamp_min(1e-9)
        return (logp - torch.log(-torch.log(u))).argmax(-1)


class RandomPolicy:
    def act(self, state, gen=None):
        return torch.randint(0, len(MOVES), state.shape[:-1], generator=gen)


class Critic:
    def __init__(self, members: int, gen):
        self.net = Net(members, 2, 1, gen, 0.01)
        self.params = self.net.params

    def __call__(self, state):
        return self.net(state).squeeze(-1)
