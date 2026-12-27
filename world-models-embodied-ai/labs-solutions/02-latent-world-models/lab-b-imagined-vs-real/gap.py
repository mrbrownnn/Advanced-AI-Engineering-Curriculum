"""Reference: compare what the model promises with what the environment pays (Lesson WM2.4)."""
from __future__ import annotations

import torch

from arena import EPISODE
from behavior import rollout


def matched_returns(model, env, policy, start, length=EPISODE):
    imagined = rollout(model.step, policy, start, length)
    real = rollout(env.step, policy, start, length)
    return imagined[2].sum(0), real[2].sum(0), imagined, real


@torch.no_grad()
def replay(model, start, actions):
    state, rewards = start, []
    for action in actions:
        state, reward = model.step(state, action)
        rewards.append(reward)
    return torch.stack(rewards)


def first_divergence(predicted, real, tolerance):
    wrong = (predicted - real).abs() > tolerance
    return torch.where(wrong.any(0), wrong.int().argmax(0), len(real))


def visit_fraction(states, low, high):
    inside = ((states >= torch.tensor(low)) & (states <= torch.tensor(high))).all(-1)
    return inside[1:].float().mean((0, 2))
