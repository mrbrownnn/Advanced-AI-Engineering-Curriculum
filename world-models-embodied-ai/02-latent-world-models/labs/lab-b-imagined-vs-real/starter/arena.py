"""Provided. The real environment: a 2-D arena with walls, in two versions.

A state is a position (x, y) in [-1, 1]^2. Five actions: stay, or move 0.15 along one axis.
Walls stop the move. The reward of a step depends only on the position reached:

    "goal"   1 at (0.3, 0.3), falling smoothly to 0 around it
    "pit"    rises steadily from 0 at the lower left towards 1 at the upper right,
             but is -1 inside the pit, x > 0.5 and y > 0.5

Episodes last 30 steps and do not end early, so the continue flag is always 1.
Transitions are deterministic. Episodes start in the lower left, so a random policy
rarely sees the upper right corner in either version.
"""
from __future__ import annotations

import torch

MOVES = torch.tensor([[0.0, 0.0], [0.15, 0.0], [-0.15, 0.0], [0.0, 0.15], [0.0, -0.15]])
EPISODE = 30
CORNER = ((0.5, 0.5), (1.0, 1.0))        # low and high corner of the pit region, in both versions


class Arena:
    def __init__(self, kind: str = "goal"):
        assert kind in ("goal", "pit"), kind
        self.kind = kind

    def reward(self, state: torch.Tensor) -> torch.Tensor:
        if self.kind == "goal":
            return torch.exp(-((state - 0.3) ** 2).sum(-1) / (2 * 0.3 ** 2))
        return torch.where((state > 0.5).all(-1), -1.0, (state.sum(-1) + 2) / 4)

    def step(self, state: torch.Tensor, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """state [..., 2], action [...] in 0..4. Returns (next state, reward)."""
        nxt = (state + MOVES[action]).clamp(-1, 1)
        return nxt, self.reward(nxt)


def start_states(members: int, episodes: int, gen) -> torch.Tensor:
    """[members, episodes, 2], uniform in [-0.9, -0.1]^2."""
    return torch.rand(members, episodes, 2, generator=gen) * 0.8 - 0.9
