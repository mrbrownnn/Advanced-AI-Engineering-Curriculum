"""Learning in imagination (Lesson WM2.4). You write this file.

Layout: time first, then member, then batch. T imagined steps give
    states [T + 1, M, B, 2]   actions [T, M, B]   rewards [T, M, B]
rewards[t] is paid for reaching states[t + 1]. Members are independent repeats.
"""
from __future__ import annotations

import torch


def rollout(step, policy, start, length: int, gen=None):
    """Roll `policy` for `length` steps from start [M, B, 2]. Return (states, actions, rewards).

    `step(state, action) -> (next state, reward)` may be the model's or the environment's:
    this one function produces both kinds of trajectory. Choose actions with
    policy.act(state, gen). No gradients flow through a rollout.
    """
    raise NotImplementedError("HINT: the policy must see the state that `step` returned.")


def lambda_returns(rewards, continues, values, gamma: float, lam: float) -> torch.Tensor:
    """Targets [T, ...] for t = 0 .. T - 1.

    rewards, continues [T, ...]; values [T + 1, ...], where values[t] belongs to states[t].
    """
    raise NotImplementedError("HINT: go backward. What is the return at the last state?")


def return_scale(returns, previous=None, rate: float = 0.01) -> torch.Tensor:
    """Range S between the 5th and 95th percentile of returns [T, M, B], one number per member: [M].

    previous is None on the first call: return the new range. Otherwise return the moving
    average that moves by `rate` towards the new range.
    """
    raise NotImplementedError("HINT: torch.quantile over time and batch, never across members.")


def actor_critic_losses(policy, critic, states, actions, returns, scale, entropy: float = 0.01):
    """Return scalar (actor loss, critic loss).

    actor   -(log pi(a|s) * advantage + entropy * H(pi(.|s))), where the advantage is
            (returns - critic value) / max(1, scale), a constant for the actor's gradient
    critic  0.5 * (value - returns)^2, with returns constant
    states has T + 1 entries; the last one has no action. returns is [T, M, B], scale is [M].
    Take the mean over time and batch and the SUM over members, so that the gradient of
    one member does not depend on how many members there are.
    policy.log_probs(states) gives [..., 5]; critic(states) gives [...].
    """
    raise NotImplementedError("HINT: list what must be detached before you write a line.")
