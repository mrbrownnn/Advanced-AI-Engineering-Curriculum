"""Provided. Models with random weights, for timing only. Never look at images from them.

TimingDiT has the layers that cost time in a DiT: patch embedding, adaLN blocks, output layer.
It leaves out the timestep MLP and the position embedding. ToyDecoder is a small
convolutional decoder with 8x upsampling. It stands in for a VAE decoder; it is not one.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(d, elementwise_affine=False)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(approximate="tanh"), nn.Linear(4 * d, d))
        self.adaLN = nn.Linear(d, 6 * d)

    def attention(self, x, fused):
        B, N, d = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        if fused:
            out = F.scaled_dot_product_attention(q, k, v)
        else:
            scores = q @ k.transpose(-2, -1) * (d // self.heads) ** -0.5   # B x heads x N x N, stored
            out = scores.softmax(dim=-1) @ v
        return self.proj(out.transpose(1, 2).reshape(B, N, d))

    def forward(self, x, c, fused):
        s1, k1, g1, s2, k2, g2 = self.adaLN(F.silu(c)).unsqueeze(1).chunk(6, dim=-1)
        x = x + g1 * self.attention(self.norm(x) * (1 + k1) + s1, fused)
        return x + g2 * self.mlp(self.norm(x) * (1 + k2) + s2)


class TimingDiT(nn.Module):
    def __init__(self, width=64, depth=2, heads=4, patch=2, channels=4, classes=1000):
        super().__init__()
        self.width, self.depth, self.heads, self.patch, self.fused = width, depth, heads, patch, True
        self.embed = nn.Conv2d(channels, width, patch, stride=patch)
        self.classes = nn.Embedding(classes + 1, width)
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(depth))
        self.out = nn.Linear(width, patch * patch * channels)

    def forward(self, x, t, y):
        h = self.embed(x)
        rows, cols = h.shape[-2:]
        h = h.flatten(2).transpose(1, 2)
        c = self.classes(y) + (t / 1000).to(h.dtype)[:, None]
        for block in self.blocks:
            h = block(h, c, self.fused)
        h = self.out(h).transpose(1, 2).reshape(x.shape[0], -1, rows, cols)
        return F.pixel_shuffle(h, self.patch)


class ToyDecoder(nn.Module):
    def __init__(self, channels=4, widths=(32, 16, 8)):
        super().__init__()
        layers, last = [], channels
        for w in widths:
            layers += [nn.Conv2d(last, w, 3, padding=1), nn.SiLU(), nn.Upsample(scale_factor=2)]
            last = w
        self.net = nn.Sequential(*layers, nn.Conv2d(last, 3, 3, padding=1))

    def forward(self, z):
        return self.net(z)
