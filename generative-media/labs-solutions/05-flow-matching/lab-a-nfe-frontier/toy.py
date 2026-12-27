"""Provided. The 2-D target, its exact velocity field, a small network, and the metric.

Target: eight Gaussians on a circle, RADIUS from the origin, standard deviation STD.
Noise: a standard normal. Time convention of this module: t = 0 is noise, t = 1 is data.
"""
from __future__ import annotations

import copy
import math

import torch
from torch import nn

RADIUS, STD = 2.0, 0.15
_ANGLES = torch.arange(8) * (2 * math.pi / 8)
CENTERS = RADIUS * torch.stack([_ANGLES.cos(), _ANGLES.sin()], dim=1)


def rng(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def sample_noise(n: int, gen) -> torch.Tensor:
    return torch.randn(n, 2, generator=gen)


def sample_data(n: int, gen) -> torch.Tensor:
    return CENTERS[torch.randint(8, (n,), generator=gen)] + STD * torch.randn(n, 2, generator=gen)


def exact_field(x: torch.Tensor, t: float) -> torch.Tensor:
    """v*(x, t) = E[x1 - x0 | x_t = x] for independent pairs. No training, no approximation.

    Given one mode, (x0, x1, x_t) are jointly Gaussian, so the conditional mean is linear
    in x. The modes are then averaged with their posterior probabilities.
    """
    var = (t * STD) ** 2 + (1 - t) ** 2                          # variance of x_t inside one mode
    offset = x[:, None, :] - t * CENTERS                         # [batch, mode, 2]
    weight = torch.softmax(-(offset ** 2).sum(-1) / (2 * var), dim=1)
    per_mode = CENTERS + (t * STD ** 2 - (1 - t)) / var * offset
    return (weight[..., None] * per_mode).sum(1)


class VelocityNet(nn.Module):
    """model(x, t): x is [batch, 2]; t is a number or a [batch] tensor."""

    def __init__(self, width: int = 128, seed: int = 0):
        super().__init__()
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            self.net = nn.Sequential(nn.Linear(2 + 9, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                                     nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 2))

    def forward(self, x, t):
        t = torch.as_tensor(t, dtype=x.dtype).expand(len(x))
        phase = t[:, None] * math.pi * torch.tensor([1.0, 2.0, 4.0, 8.0])
        return self.net(torch.cat([x, t[:, None], phase.sin(), phase.cos()], dim=1))


def fit(loss_fn, next_batch, steps: int, seed: int = 0, start: VelocityNet | None = None, lr: float = 2e-3):
    """Train with Adam and a cosine learning rate. Returns (sampling-ready model, losses).

    loss_fn(model, x0, x1, t) -> scalar; next_batch() -> (x0, x1). t is uniform on [0, 1).
    start: a model to continue from; it is copied, not changed.
    """
    model = copy.deepcopy(start) if start is not None else VelocityNet(seed=seed)
    model.requires_grad_(True)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    gen, losses = rng(seed + 77), []
    for _ in range(steps):
        x0, x1 = next_batch()
        loss = loss_fn(model, x0, x1, torch.rand(len(x0), generator=gen))
        opt.zero_grad()
        loss.backward()
        opt.step()
        schedule.step()
        losses.append(loss.item())
    return model.requires_grad_(False), losses


def independent_batches(batch: int, seed: int):
    """Noise and data drawn independently: the pairing used in Lesson GM5.2."""
    gen = rng(seed + 1000)
    return lambda: (sample_noise(batch, gen), sample_data(batch, gen))


class Counted:
    """Wraps a field and counts its evaluations (NFE). Also records the times it was asked for."""

    def __init__(self, field):
        self.field, self.times = field, []

    @property
    def nfe(self) -> int:
        return len(self.times)

    def __call__(self, x, t):
        self.times.append(float(t))
        return self.field(x, t)


def sliced_w2(a: torch.Tensor, b: torch.Tensor, directions: int = 32) -> float:
    """Sliced 2-Wasserstein distance between two equally sized 2-D samples. Lower is better.

    Two independent samples of the same distribution do not give 0. Measure that floor.
    """
    angle = (torch.arange(directions) + 0.5) * math.pi / directions
    axes = torch.stack([angle.cos(), angle.sin()])
    gap = (a @ axes).sort(dim=0).values - (b @ axes).sort(dim=0).values
    return float((gap ** 2).mean().sqrt())
