"""Provided. A small synthetic control world with three separate difficulties.

One frame is 11 numbers:
    0..7   a blob that shows the agent's position x in [-1, 1]
    8, 9   an object, on the left lamp or on the right lamp (both 0 before the first drop)
    10     the cue, +3 or -3, visible only in the first frame
One action is 3 numbers: (move in {-1, 0, 1}, drop in {0, 1}, ask in {0, 1}).

    move   x changes by 0.2 * move and stops at the walls: predictable, needs integration
    drop   the object appears left or right, 50/50, and stays until the next drop: not predictable
    ask    the reward of that step equals the cue: predictable, needs memory. Otherwise reward is 0

Index convention, as in Lesson WM2.2: actions[:, t] is the action that led INTO frame t
(a_{t-1} in the lesson). actions[:, 0] is all zeros.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

POSITION, OBJECT, CUE = slice(0, 8), slice(8, 10), 10
OBS_DIM, ACTION_DIM = 11, 3
_CENTERS = torch.linspace(-1, 1, 8)


@dataclass
class Batch:
    obs: torch.Tensor       # [B, T, OBS_DIM]
    actions: torch.Tensor   # [B, T, ACTION_DIM]
    reward: torch.Tensor    # [B, T]
    x: torch.Tensor         # [B, T] true position
    side: torch.Tensor      # [B, T] object: -1 left, +1 right, 0 none yet
    cue: torch.Tensor       # [B] +1 or -1


def random_actions(n: int, steps: int, gen, p_drop: float = 0.1, p_ask: float = 0.5) -> torch.Tensor:
    move = torch.randint(-1, 2, (n, steps), generator=gen).float()
    drop = (torch.rand(n, steps, generator=gen) < p_drop).float()
    ask = (torch.rand(n, steps, generator=gen) < p_ask).float()
    actions = torch.stack([move, drop, ask], -1)
    actions[:, 0] = 0
    return actions


def simulate(actions: torch.Tensor, gen) -> Batch:
    n, steps, _ = actions.shape
    cue = torch.randint(0, 2, (n,), generator=gen).float() * 2 - 1
    x, side = torch.rand(n, generator=gen) * 2 - 1, torch.zeros(n)
    coin = torch.randint(0, 2, (n, steps), generator=gen).float() * 2 - 1
    xs, sides = [], []
    for t in range(steps):
        x = (x + 0.2 * actions[:, t, 0]).clamp(-1, 1)
        side = torch.where(actions[:, t, 1] > 0, coin[:, t], side)
        xs.append(x)
        sides.append(side)
    x, side = torch.stack(xs, 1), torch.stack(sides, 1)
    obs = torch.zeros(n, steps, OBS_DIM)
    obs[..., POSITION] = torch.exp(-((x[..., None] - _CENTERS) ** 2) / 0.08)
    obs[..., 8], obs[..., 9] = (side < 0).float(), (side > 0).float()
    obs[:, 0, CUE] = 3 * cue
    return Batch(obs, actions, actions[..., 2] * cue[:, None], x, side, cue)


def sample_batch(n: int, steps: int, gen) -> Batch:
    return simulate(random_actions(n, steps, gen), gen)
