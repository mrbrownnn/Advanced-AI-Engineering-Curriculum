"""Two very small Vision Transformers with frozen weights. Provided; not part of any exercise.

toy-clip    CLIP constants, center crop, CLS pooling, LayerNorm before the blocks, QuickGELU, no conv bias
toy-siglip  0.5 / 0.5 constants, squash, average pooling, no CLS, GELU, conv bias
Both: 56 px, patch 8, width 48, 3 blocks, 4 heads. They name the shape, the colour and the cell of a scene.
They copy the STRUCTURE of the named families. Their numbers say nothing about the released models.
"""
from __future__ import annotations

import pathlib
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from geometry_ops import CLIP_MEAN, CLIP_STD, HALF

HERE = pathlib.Path(__file__).resolve().parent
torch.set_num_threads(1)


@dataclass(frozen=True)
class Config:
    name: str
    mean: tuple
    std: tuple
    policy: str
    cls: bool
    quick_gelu: bool
    size: int = 56
    patch: int = 8
    dim: int = 48
    depth: int = 3
    heads: int = 4

    @property
    def grid(self) -> int:
        return self.size // self.patch

    @property
    def prefix(self) -> int:
        """Rows of the position table that belong to no patch."""
        return int(self.cls)


CONFIGS = {"toy-clip": Config("toy-clip", CLIP_MEAN, CLIP_STD, "crop", True, True),
           "toy-siglip": Config("toy-siglip", HALF, HALF, "squash", False, False)}


class Block(nn.Module):
    def __init__(self, dim, heads, quick):
        super().__init__()
        self.heads, self.quick = heads, quick
        self.ln1, self.ln2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv, self.out = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.up, self.down = nn.Linear(dim, 4 * dim), nn.Linear(4 * dim, dim)

    def forward(self, z):
        b, n, d = z.shape
        q, k, v = self.qkv(self.ln1(z)).view(b, n, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        z = z + self.out(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, d))
        h = self.up(self.ln2(z))
        return z + self.down(h * torch.sigmoid(1.702 * h) if self.quick else F.gelu(h))


class TinyViT(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.conv = nn.Conv2d(3, cfg.dim, cfg.patch, cfg.patch, bias=not cfg.cls)
        self.cls = nn.Parameter(torch.randn(cfg.dim) * 0.02) if cfg.cls else None
        self.pos = nn.Parameter(torch.randn(cfg.grid ** 2 + cfg.prefix, cfg.dim) * 0.02)
        self.ln_pre = nn.LayerNorm(cfg.dim) if cfg.cls else nn.Identity()
        self.blocks = nn.ModuleList(Block(cfg.dim, cfg.heads, cfg.quick_gelu) for _ in range(cfg.depth))
        self.ln_post = nn.LayerNorm(cfg.dim)
        self.heads = nn.ModuleList(nn.Linear(cfg.dim, k) for k in (4, 4, 9))    # shape, colour, cell

    def forward(self, x, pos=None):
        """x: (B, 3, H, W). pos: a replacement position table, prefix rows first.

        Returns a dict: patch_embed (B, N, D), tokens (after adding positions), patches (B, N, D), pooled (B, D).
        """
        pos = self.pos if pos is None else pos
        e = self.conv(x).flatten(2).transpose(1, 2)
        z = torch.cat([self.cls.expand(len(x), 1, -1), e], 1) if self.cfg.cls else e
        if z.shape[1] != len(pos):
            raise ValueError(f"input {tuple(x.shape[2:])} gives {z.shape[1]} tokens, the position table has {len(pos)} rows")
        tokens = z + pos
        z = self.ln_pre(tokens)
        for block in self.blocks:
            z = block(z)
        z = self.ln_post(z)
        patches = z[:, self.cfg.prefix:]
        return {"patch_embed": e, "tokens": tokens, "patches": patches,
                "pooled": z[:, 0] if self.cfg.cls else patches.mean(1)}

    def predict(self, pooled):
        """Three log-probability tables: shape, colour, cell."""
        return [h(pooled).log_softmax(-1) for h in self.heads]


def load(name: str) -> TinyViT:
    model = TinyViT(CONFIGS[name])
    with np.load(HERE / f"{name}.npz") as z:
        model.load_state_dict({k: torch.from_numpy(z[k].astype(np.float32)) for k in z.files})
    return model.eval().requires_grad_(False)


def cosine(a, b) -> torch.Tensor:
    """Cosine along the last axis."""
    return F.cosine_similarity(torch.as_tensor(a).float(), torch.as_tensor(b).float(), dim=-1)


def top1(model, pooled, scenes) -> np.ndarray:
    """(n, 3) booleans: shape, colour and cell correct."""
    want = np.array([s.labels for s in scenes])
    return np.stack([p.argmax(-1).numpy() for p in model.predict(pooled)], 1) == want
