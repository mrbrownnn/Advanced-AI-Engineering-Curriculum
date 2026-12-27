"""Provided. A synthetic denoising task and a training loop that takes seconds on a CPU.

Each clean latent is one plane wave over the whole grid. The class sets its direction; the
phase and the channel mix are random. The model sees a noisy latent and predicts the noise.
Noise is strong, so one patch says little about the wave and many patches together say a lot.
"""
from __future__ import annotations

import math

import torch

from dit import Config

CLASSES = 4
TASK = Config(latent=8, channels=2, patch=2, width=32, depth=2, heads=4, classes=CLASSES, learn_sigma=False)


def batch(size: int, gen: torch.Generator):
    """(noisy latent, timestep, class, noise)."""
    y = torch.randint(CLASSES, (size,), generator=gen)
    angle = y * math.pi / CLASSES
    grid = torch.arange(TASK.latent).float()
    rows, cols = torch.meshgrid(grid, grid, indexing="ij")
    phase = 2 * math.pi * torch.rand(size, 1, 1, 1, generator=gen)
    wave = 2 * math.pi / 4 * (angle.cos()[:, None, None] * rows + angle.sin()[:, None, None] * cols)
    offset = torch.arange(TASK.channels).float()[None, :, None, None] * math.pi / 2
    clean = math.sqrt(2) * torch.sin(wave[:, None] + phase + offset)
    t = torch.randint(200, 800, (size,), generator=gen)
    keep = torch.cos(t / 1000 * math.pi / 2)[:, None, None, None]
    noise = torch.randn(clean.shape, generator=gen)
    return keep * clean + (1 - keep ** 2).sqrt() * noise, t, y, noise


def train(model, steps: int = 300, seed: int = 0, lr: float = 3e-3, size: int = 64) -> list[float]:
    """Adam on the mean squared error of the predicted noise. Returns the loss of each step."""
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    losses = []
    for _ in range(steps):
        x, t, y, noise = batch(size, gen)
        loss = ((model(x, t, y) - noise) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses


def held_out_loss(model, seed: int = 10_000) -> float:
    """Loss on 1,024 fresh latents. Predicting zero gives about 1.0."""
    x, t, y, noise = batch(1024, torch.Generator().manual_seed(seed))
    with torch.no_grad():
        return ((model(x, t, y) - noise) ** 2).mean().item()


def strip_patchify(x, p):
    """Tokens cut as p*p consecutive pixels of the flattened grid. Used by run_breaks.py."""
    B, C, H, W = x.shape
    return x.permute(0, 2, 3, 1).reshape(B, H * W // (p * p), p * p * C)


def strip_unpatchify(tokens, p, height, width):
    B = tokens.shape[0]
    return tokens.reshape(B, height, width, -1).permute(0, 3, 1, 2)
