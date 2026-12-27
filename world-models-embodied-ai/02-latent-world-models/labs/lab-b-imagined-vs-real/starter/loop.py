"""Provided. Alternates real data collection, model fitting, and learning in imagination."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from arena import EPISODE, Arena, start_states
from behavior import actor_critic_losses, lambda_returns, return_scale, rollout
from gap import matched_returns
from nets import Critic, Policy, RandomPolicy, WorldModel


@dataclass(frozen=True)
class Config:
    world: str = "goal"        # see arena.py
    horizon: int = 15          # imagined steps H
    lam: float = 0.95
    updates: int = 100         # model updates AND actor-critic updates per round
    episodes: int = 4          # new real episodes per round
    rounds: int = 5
    online: bool = True        # False: all real data is collected before training, by a random policy
    members: int = 8           # independent repeats
    batch: int = 64
    gamma: float = 0.97
    lr: float = 3e-3

    @property
    def train_ratio(self) -> float:
        """Imagined steps per real environment step."""
        return self.updates * self.batch * self.horizon / (self.episodes * EPISODE)


def _update(opt, loss):
    opt.zero_grad()
    loss.backward()
    opt.step()


def run(cfg: Config, seed: int = 0, extra_reward=None):
    """Return (model, policy, buffer, rows). rows has one entry per round and member.

    buffer is (state, action, next state, reward), each [members, real steps, ...].
    Round 0 collects with a random policy, later rounds with the current one (sampled).
    """
    torch.set_num_threads(1)
    gen = torch.Generator().manual_seed(seed)
    m, env = cfg.members, Arena(cfg.world)
    model, policy, critic = WorldModel(m, gen), Policy(m, gen), Critic(m, gen)
    model.extra_reward = extra_reward
    opts = [torch.optim.Adam(net.params, lr=cfg.lr) for net in (model, policy, critic)]
    test_starts = start_states(m, 10, torch.Generator().manual_seed(10_000 + seed))
    buffer, scale, rows = None, None, []
    take = lambda x, i: x.gather(1, i.reshape(*i.shape, *[1] * (x.dim() - 2)).expand(-1, -1, *x.shape[2:]))
    for r in range(cfg.rounds):
        behave = policy if r and cfg.online else RandomPolicy()
        episodes = cfg.episodes if cfg.online else cfg.episodes * cfg.rounds * (r == 0)
        s, a, rew = rollout(env.step, behave, start_states(m, episodes, gen), EPISODE, gen)
        new = [x.transpose(0, 1).flatten(1, 2) for x in (s[:-1], a, s[1:], rew)]
        buffer = new if buffer is None else [torch.cat(pair, 1) for pair in zip(buffer, new)]
        size = buffer[0].shape[1]
        for _ in range(cfg.updates):
            pick = torch.randint(0, size, (m, cfg.batch), generator=gen)
            _update(opts[0], model.loss(*(take(x, pick) for x in buffer)))
        for _ in range(cfg.updates):
            start = take(buffer[0], torch.randint(0, size, (m, cfg.batch), generator=gen))
            states, actions, rewards = rollout(model.step, policy, start, cfg.horizon, gen)
            with torch.no_grad():
                target = lambda_returns(rewards, torch.ones_like(rewards), critic(states), cfg.gamma, cfg.lam)
            scale = return_scale(target, scale)
            actor, value = actor_critic_losses(policy, critic, states, actions, target, scale)
            _update(opts[1], actor)
            _update(opts[2], value)
        imagined, real, _, _ = matched_returns(model, env, policy, test_starts)
        for k in range(m):
            rows.append({"round": r, "member": k, "real_steps": size, "imagined": float(imagined[k].mean()),
                         "real": float(real[k].mean()), "gap": float((imagined - real)[k].mean())})
    return model, policy, buffer, rows
