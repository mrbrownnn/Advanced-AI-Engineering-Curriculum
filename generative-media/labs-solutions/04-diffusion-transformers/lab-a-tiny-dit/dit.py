"""A small class-conditional DiT with adaLN-Zero (Lesson GM4.2).

You write `modulate`, `DiTBlock.forward` and `initialize_conditioning`. The rest is wiring.
Layer sizes follow the reference DiT, so the same code builds DiT-XL/2 on the "meta"
device, where tensors have shapes but no storage.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from patch import num_tokens, patchify, unpatchify

T_FREQ = 256   # size of the sinusoidal timestep features


@dataclass(frozen=True)
class Config:
    latent: int = 8            # latent side, in latent pixels
    channels: int = 4
    patch: int = 2
    width: int = 32            # d; must be divisible by 4 and by heads
    depth: int = 2             # L
    heads: int = 4
    classes: int = 1000        # the class table has one extra row, the null class
    learn_sigma: bool = True   # doubles the output channels

    @property
    def tokens(self) -> int:
        return num_tokens(self.latent, self.patch)

    @property
    def out_channels(self) -> int:
        return self.channels * (2 if self.learn_sigma else 1)


XL2 = Config(latent=32, patch=2, width=1152, depth=28, heads=16)


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """x * (1 + scale) + shift. x is (B, N, d); shift and scale are (B, d), one vector per sample."""
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class Attention(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)

    def forward(self, x):
        B, N, d = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        return self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, d))


class MLP(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.fc1, self.proj = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x):
        return self.proj(F.gelu(self.fc1(x), approximate="tanh"))


class DiTBlock(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(d, heads)
        self.norm2 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.mlp = MLP(d)
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(d, 6 * d))

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """x: (B, N, d) tokens. c: (B, d), one conditioning vector per sample.

        self.adaLN(c) holds six vectors of length d per sample, in this order:
        shift, scale, gate for attention, then shift, scale, gate for the MLP.
        """
        shift1, scale1, gate1, shift2, scale2, gate2 = self.adaLN(c).chunk(6, dim=-1)
        x = x + gate1.unsqueeze(1) * self.attn(modulate(self.norm1(x), shift1, scale1))
        return x + gate2.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift2, scale2))


class FinalLayer(nn.Module):
    def __init__(self, d: int, values: int):
        super().__init__()
        self.norm = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(d, 2 * d))   # shift, scale
        self.linear = nn.Linear(d, values)

    def forward(self, x, c):
        shift, scale = self.adaLN(c).chunk(2, dim=-1)
        return self.linear(modulate(self.norm(x), shift, scale))


def sincos_2d(side: int, d: int) -> torch.Tensor:
    """(side*side, d) fixed position embedding: half the width for the row, half for the column."""
    omega = 1.0 / 10000 ** (torch.arange(d // 4, dtype=torch.float64) / (d // 4))
    angles = torch.arange(side, dtype=torch.float64)[:, None] * omega
    one = torch.cat([angles.sin(), angles.cos()], dim=1)
    rows = one[:, None, :].expand(side, side, d // 2)
    cols = one[None, :, :].expand(side, side, d // 2)
    return torch.cat([rows, cols], dim=-1).reshape(side * side, d).float()


def timestep_features(t: torch.Tensor) -> torch.Tensor:
    half = T_FREQ // 2
    omega = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    angles = t[:, None].float() * omega
    return torch.cat([angles.cos(), angles.sin()], dim=1)


class TinyDiT(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg, d = cfg, cfg.width
        self.to_tokens, self.to_grid = patchify, unpatchify   # attributes, so that an experiment can swap them
        self.x_embed = nn.Linear(cfg.patch ** 2 * cfg.channels, d)
        self.pos = nn.Parameter(sincos_2d(cfg.latent // cfg.patch, d).to(self.x_embed.weight.device),
                                requires_grad=False)
        self.t_embed = nn.Sequential(nn.Linear(T_FREQ, d), nn.SiLU(), nn.Linear(d, d))
        self.y_embed = nn.Embedding(cfg.classes + 1, d)
        self.blocks = nn.ModuleList(DiTBlock(d, cfg.heads) for _ in range(cfg.depth))
        self.final = FinalLayer(d, cfg.patch ** 2 * cfg.out_channels)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
        initialize_conditioning(self)

    def forward(self, x, t, y):
        """x: (B, C, H, W) noisy latent. t: (B,) timesteps. y: (B,) class ids."""
        height, width = x.shape[-2:]
        c = self.t_embed(timestep_features(t)) + self.y_embed(y)
        h = self.x_embed(self.to_tokens(x, self.cfg.patch)) + self.pos
        for block in self.blocks:
            h = block(h, c)
        return self.to_grid(self.final(h, c), self.cfg.patch, height, width)


def initialize_conditioning(model: TinyDiT) -> None:
    """Set the adaLN-Zero start in place. Every other weight keeps the value it has.

    Afterwards each block is exactly the identity for any x and c, the final layer has no
    shift or scale, and the model output is exactly zero.
    """
    layers = [b.adaLN[-1] for b in model.blocks] + [model.final.adaLN[-1], model.final.linear]
    for layer in layers:
        nn.init.zeros_(layer.weight)
        nn.init.zeros_(layer.bias)
