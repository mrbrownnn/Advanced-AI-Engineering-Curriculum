"""The data: 8 equal Gaussians on a ring. Provided."""
from __future__ import annotations

import math

import torch

MODES, RADIUS, STD = 8, 2.0, 0.1
_ANGLE = torch.arange(MODES) * 2 * math.pi / MODES
CENTERS = RADIUS * torch.stack([torch.cos(_ANGLE), torch.sin(_ANGLE)], 1)      # (8, 2)


def noise(n: int, gen: torch.Generator, dims: int = 4) -> torch.Tensor:
    """Standard normal input for every sampler in this lab, shape (n, 4)."""
    return torch.randn(n, dims, generator=gen)


def from_noise(z: torch.Tensor, modes=range(MODES)) -> torch.Tensor:
    """Exact samples from the listed modes: columns 0-1 give the offset, column 2 picks the mode."""
    modes = torch.tensor(list(modes))
    u = 0.5 * (1 + torch.erf(z[:, 2] / math.sqrt(2)))
    pick = modes[(u * len(modes)).long().clamp(max=len(modes) - 1)]
    return CENTERS[pick] + STD * z[:, :2]


def sample_ring(n: int, seed: int) -> torch.Tensor:
    """n real points, shape (n, 2)."""
    return from_noise(noise(n, torch.Generator().manual_seed(seed)))
