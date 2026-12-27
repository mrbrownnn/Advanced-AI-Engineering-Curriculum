"""Reference: a small recurrent state-space model with ablation switches (Lesson WM2.2)."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from world import ACTION_DIM, OBS_DIM


@dataclass(frozen=True)
class Config:
    deterministic: bool = True    # False: h_t forgets h_{t-1}
    stochastic: bool = True       # False: z_t is the probability vector, never a sample
    free_nats: float = 1.0        # 0 turns free bits off
    beta_dyn: float = 1.0
    beta_rep: float = 0.1
    unimix: float = 0.01
    hidden: int = 48
    variables: int = 4
    classes: int = 8

    @property
    def z_dim(self) -> int:
        return self.variables * self.classes


class RSSM(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        d, z = cfg.hidden, cfg.z_dim
        self.cell = nn.GRUCell(z + ACTION_DIM, d)
        with torch.no_grad():                          # start with a GRU that mostly keeps h
            self.cell.bias_ih[d:2 * d] += 1.0
        self.prior_net = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, z))
        self.post_net = nn.Sequential(nn.Linear(d + OBS_DIM, d), nn.SiLU(), nn.Linear(d, z))
        self.decoder = nn.Sequential(nn.Linear(d + z, d), nn.SiLU(), nn.Linear(d, OBS_DIM))
        self.reward = nn.Sequential(nn.Linear(d + z, d), nn.SiLU(), nn.Linear(d, 1))

    def probs(self, logits):
        c = self.cfg
        p = logits.unflatten(-1, (c.variables, c.classes)).softmax(-1)
        return (1 - c.unimix) * p + c.unimix / c.classes

    def sample(self, probs, gen):
        if not self.cfg.stochastic:
            return probs.flatten(-2)
        u = torch.rand(probs.shape, generator=gen).clamp_min(1e-9)
        index = (probs.log() - torch.log(-torch.log(u))).argmax(-1)
        hard = nn.functional.one_hot(index, self.cfg.classes).to(probs.dtype)
        return (hard + (probs - probs.detach())).flatten(-2)

    def recurrent(self, h, z, action):
        if not self.cfg.deterministic:
            h = torch.zeros_like(h)
        return self.cell(torch.cat([z, action], -1), h)

    def prior(self, h):
        return self.probs(self.prior_net(h))

    def posterior(self, h, obs):
        return self.probs(self.post_net(torch.cat([h, obs], -1)))

    def initial(self, n):
        return torch.zeros(n, self.cfg.hidden), torch.zeros(n, self.cfg.z_dim)

    def observe(self, obs, actions, gen):
        h, z = self.initial(len(obs))
        hs, zs, posts = [], [], []
        for t in range(obs.shape[1]):
            h = self.recurrent(h, z, actions[:, t])
            post = self.posterior(h, obs[:, t])
            z = self.sample(post, gen)
            hs.append(h)
            zs.append(z)
            posts.append(post)
        h = torch.stack(hs, 1)
        return {"h": h, "z": torch.stack(zs, 1), "post": torch.stack(posts, 1), "prior": self.prior(h)}

    def imagine(self, h, z, actions, gen):
        hs, zs = [], []
        for t in range(actions.shape[1]):
            h = self.recurrent(h, z, actions[:, t])
            z = self.sample(self.prior(h), gen)
            hs.append(h)
            zs.append(z)
        return torch.stack(hs, 1), torch.stack(zs, 1)

    def decode(self, h, z):
        return self.decoder(torch.cat([h, z], -1))

    def predict_reward(self, h, z, actions):
        """Reward is 0 unless the action asks, so the head only has to supply the remembered cue."""
        return actions[..., 2] * self.reward(torch.cat([h, z], -1)).squeeze(-1)
