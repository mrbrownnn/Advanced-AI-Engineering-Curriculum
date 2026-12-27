"""Reference: learning in imagination (Lesson WM2.4)."""
from __future__ import annotations

import torch


@torch.no_grad()
def rollout(step, policy, start, length, gen=None):
    states, actions, rewards = [start], [], []
    for _ in range(length):
        action = policy.act(states[-1], gen)
        nxt, reward = step(states[-1], action)
        states.append(nxt)
        actions.append(action)
        rewards.append(reward)
    return torch.stack(states), torch.stack(actions), torch.stack(rewards)


def lambda_returns(rewards, continues, values, gamma, lam):
    out, ret = [], values[-1]
    for t in reversed(range(len(rewards))):
        ret = rewards[t] + gamma * continues[t] * ((1 - lam) * values[t + 1] + lam * ret)
        out.append(ret)
    return torch.stack(out[::-1])


def return_scale(returns, previous=None, rate=0.01):
    flat = returns.transpose(0, 1).flatten(1)
    low, high = torch.quantile(flat, torch.tensor([0.05, 0.95]), dim=1)
    spread = high - low
    return spread if previous is None else (1 - rate) * previous + rate * spread


def actor_critic_losses(policy, critic, states, actions, returns, scale, entropy=0.01):
    states = states[:-1].detach()
    returns = returns.detach()
    value = critic(states)
    advantage = (returns - value).detach() / scale.clamp(min=1.0)[:, None]
    logp = policy.log_probs(states)
    chosen = logp.gather(-1, actions[..., None]).squeeze(-1)
    bonus = -(logp.exp() * logp).sum(-1)
    actor = -(chosen * advantage + entropy * bonus)
    return actor.mean((0, 2)).sum(), (0.5 * (value - returns) ** 2).mean((0, 2)).sum()
