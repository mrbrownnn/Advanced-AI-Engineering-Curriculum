"""The encoder and the two decoders. Provided.

Both decoders are called as decoder(z, x) and return one logit per pixel.
- MLPDecoder ignores x: every pixel must be explained by z.
- AutoregressiveDecoder computes logit i from z and the TRUE pixels 0..i-1 (a masked
  network). It can model the image without z if it wants to.
"""
from __future__ import annotations

import torch
from torch import nn

from strokes import PIXELS


class Encoder(nn.Module):
    """x -> (mu, logvar), each of shape (batch, latent). logvar is ln(sigma^2)."""

    def __init__(self, latent: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(PIXELS, hidden), nn.ReLU(), nn.Linear(hidden, 2 * latent))

    def forward(self, x):
        return self.net(x).chunk(2, dim=-1)


class MLPDecoder(nn.Module):
    def __init__(self, latent: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(latent, hidden), nn.ReLU(), nn.Linear(hidden, PIXELS))

    def forward(self, z, x):
        return self.net(z)


class AutoregressiveDecoder(nn.Module):
    def __init__(self, latent: int, hidden: int = 128):
        super().__init__()
        self.from_x = nn.Linear(PIXELS, hidden)
        self.from_z = nn.Linear(latent, hidden)
        self.out = nn.Linear(hidden, PIXELS)
        self.skip = nn.Linear(PIXELS, PIXELS, bias=False)
        last_seen = torch.arange(hidden) % (PIXELS - 1)      # hidden unit h may read pixels 0..last_seen[h]
        pixel = torch.arange(PIXELS)
        self.register_buffer("mask_in", (pixel[None, :] <= last_seen[:, None]).float())
        self.register_buffer("mask_out", (last_seen[None, :] < pixel[:, None]).float())
        self.register_buffer("mask_skip", (pixel[None, :] < pixel[:, None]).float())

    def forward(self, z, x):
        h = nn.functional.linear(x, self.from_x.weight * self.mask_in, self.from_x.bias) + self.from_z(z)
        return (nn.functional.linear(torch.relu(h), self.out.weight * self.mask_out, self.out.bias)
                + nn.functional.linear(x, self.skip.weight * self.mask_skip))


DECODERS = {"mlp": MLPDecoder, "autoregressive": AutoregressiveDecoder}
