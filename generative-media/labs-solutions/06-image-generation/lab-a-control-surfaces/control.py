"""Reference: a ControlNet branch for the toy denoiser (Lesson GM6.2)."""
from __future__ import annotations

import copy

import torch
from torch import nn

from nets import WIDTH, Encoder


def zero_module(module: nn.Module) -> nn.Module:
    for p in module.parameters():
        nn.init.zeros_(p)
    return module


class ControlledDenoiser(nn.Module):
    def __init__(self, base: nn.Module):
        super().__init__()
        self.base = base
        self.copy = copy.deepcopy(base.encoder)
        self.copy.requires_grad_(True)
        self.base.requires_grad_(False)
        self.hint = nn.Sequential(nn.Conv2d(1, WIDTH, 3, 1, 1), nn.SiLU())
        self.zero_in = zero_module(nn.Conv2d(WIDTH, WIDTH, 1))
        self.zero_out = nn.ModuleList(zero_module(nn.Conv2d(c, c, 1)) for c in Encoder.CHANNELS)

    def forward(self, x, t, prompt, control=None, control_scale: float = 1.0):
        if control is None:
            return self.base(x, t, prompt)
        h = self.copy(x, self.base.embed(t, prompt), stem_add=self.zero_in(self.hint(control)))
        return self.base(x, t, prompt, residuals=[control_scale * z(f) for z, f in zip(self.zero_out, h)])
