"""Provided. Synthetic 16x16 images of abstract shapes. Plain PyTorch, seeded.

A "prompt" is the index of a shape in PROMPTS. Position, size, brightness, and the
background gradient are free, so one prompt has many correct images. Pixels are in [-1, 1].
"""
from __future__ import annotations

import torch

SIZE = 16
PROMPTS = ("disc", "square", "cross", "ring")
NULL = len(PROMPTS)          # index of the empty prompt


def make_images(prompt: torch.Tensor, seed: int) -> torch.Tensor:
    """prompt: LongTensor [B]. Returns images [B, 1, SIZE, SIZE]."""
    g = torch.Generator().manual_seed(seed)
    u = torch.rand(len(prompt), 7, generator=g)
    grid = torch.arange(SIZE).float()
    dy = (grid.view(1, -1, 1) - (6.0 + 3.0 * u[:, 0]).view(-1, 1, 1)).expand(-1, SIZE, SIZE)
    dx = (grid.view(1, 1, -1) - (6.0 + 3.0 * u[:, 1]).view(-1, 1, 1)).expand(-1, SIZE, SIZE)
    r = (3.2 + 2.0 * u[:, 2]).view(-1, 1, 1)
    radius, box = (dx**2 + dy**2).sqrt(), torch.maximum(dx.abs(), dy.abs())
    arm = torch.minimum(torch.maximum(dx.abs() - r, dy.abs() - 0.3 * r),
                        torch.maximum(dy.abs() - r, dx.abs() - 0.3 * r))
    signed = torch.stack([radius - r, box - 0.9 * r, arm, (radius - 0.8 * r).abs() - 0.2 * r], 1)
    inside = torch.sigmoid(-3.0 * signed[torch.arange(len(prompt)), prompt])
    back = -0.7 + 0.03 * ((2 * u[:, 3] - 1).view(-1, 1, 1) * (grid.view(1, -1, 1) - 7.5)
                          + (2 * u[:, 4] - 1).view(-1, 1, 1) * (grid.view(1, 1, -1) - 7.5))
    front = (0.2 + 0.7 * u[:, 5]).view(-1, 1, 1)
    return (back * (1 - inside) + front * inside).unsqueeze(1).clamp(-1, 1)


def edge_map(images: torch.Tensor) -> torch.Tensor:
    """Binary edges [B, 1, H, W]: finite-difference gradient above half the image's own maximum."""
    x = torch.nn.functional.pad(images, (1, 1, 1, 1), mode="replicate")
    gx = (x[:, :, 1:-1, 2:] - x[:, :, 1:-1, :-2]) / 2
    gy = (x[:, :, 2:, 1:-1] - x[:, :, :-2, 1:-1]) / 2
    mag = (gx**2 + gy**2).sqrt()
    return (mag > 0.5 * mag.amax((1, 2, 3), keepdim=True).clamp_min(1e-6)).float()
