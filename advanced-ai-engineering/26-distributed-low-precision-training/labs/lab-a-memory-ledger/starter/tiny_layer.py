"""Provided. A tiny real attention layer, and a memory-saving wrapper around any segment.

These run real PyTorch on the CPU. `checkpoint(fn, x)` returns fn(x), keeps only x, and
runs fn again during backward to get the gradients.
"""
from __future__ import annotations

import torch
from torch import nn

from bugged_checkpoint import checkpoint


class TinyLayer(nn.Module):
    """x + out(dropout(softmax(QK^T)) V), then x + MLP(x). Input [batch, seq, h]."""

    def __init__(self, h: int = 32, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.h, self.heads, self.p = h, heads, dropout
        self.qkv = nn.Linear(h, 3 * h)
        self.out = nn.Linear(h, h)
        self.up, self.down = nn.Linear(h, 4 * h), nn.Linear(4 * h, h)

    def core(self, qkv):
        """The part that owns the [seq, seq] tensors."""
        b, s, _ = qkv.shape
        q, k, v = (t.reshape(b, s, self.heads, -1).transpose(1, 2) for t in qkv.chunk(3, dim=-1))
        scores = (q @ k.transpose(-1, -2)) / (self.h // self.heads) ** 0.5
        att = torch.dropout(scores.softmax(-1), self.p, self.training)
        return (att @ v).transpose(1, 2).reshape(b, s, self.h)

    def body(self, x, core):
        x = x + self.out(core(self.qkv(x)))
        return x + torch.dropout(self.down(torch.relu(self.up(x))), self.p, self.training)

    def forward(self, x, policy: str = "none"):
        if policy == "full":
            return checkpoint(lambda t: self.body(t, self.core), x)
        if policy == "selective":
            return self.body(x, lambda t: checkpoint(self.core, t))
        return self.body(x, self.core)
