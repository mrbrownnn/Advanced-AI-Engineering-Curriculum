"""PROVIDED. A tiny Conformer-like encoder that reads exactly what your masks allow.

One block: x -> x + attention(x) -> x + depthwise convolution(x) -> x + feed-forward(x).
Attention and convolution both take a boolean "reads" matrix: reads[i, j] is True when
output frame i may read input frame j. Layer normalisation works on one frame at a time,
so it moves nothing between frames.
"""
from __future__ import annotations

import torch
from torch import nn

from masks import chunk_mask, conv_reads

torch.set_num_threads(1)
FRAME_S = 0.04          # 10 ms features, 4x subsampling (README Lesson 11.2)
MAX_REL = 16


class Block(nn.Module):
    def __init__(self, d, kernel, mode):
        super().__init__()
        self.kernel, self.first_offset = kernel, -(kernel - 1) if mode == "causal" else -(kernel // 2)
        self.norm_a, self.norm_c, self.norm_f = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.q, self.k, self.v, self.out = (nn.Linear(d, d, bias=False) for _ in range(4))
        self.rel = nn.Parameter(torch.zeros(2 * MAX_REL + 1))        # bias per relative position
        self.weight = nn.Parameter(torch.randn(kernel, d) * 0.3)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def attend(self, x, context, reads, past=0):
        """x: (..., T, d) queries; context: (..., past + T, d); reads: (T, past + T)."""
        q, c = self.norm_a(x), self.norm_a(context)
        score = self.q(q) @ self.k(c).transpose(-1, -2) / q.shape[-1] ** 0.5
        i, j = torch.arange(x.shape[-2]) + past, torch.arange(context.shape[-2])
        score = score + self.rel[(j[None] - i[:, None]).clamp(-MAX_REL, MAX_REL) + MAX_REL]
        return self.out(score.masked_fill(~reads, -torch.inf).softmax(-1) @ self.v(c))

    def convolve(self, x, reads):
        t, h = x.shape[-2], self.norm_c(x)
        j = torch.arange(t)[:, None] + self.first_offset + torch.arange(self.kernel)[None]
        inside = (j >= 0) & (j < t)
        j = j.clamp(0, t - 1)
        use = (inside & reads.gather(1, j)).to(x.dtype)              # (T, kernel)
        return (h[..., j, :] * use[..., None] * self.weight).sum(-2)

    def feed(self, x):
        return self.ff(self.norm_f(x))


class ToyEncoder(nn.Module):
    """forward(x): x is (..., T, d_in); returns (..., T, d_out). chunk <= 0 means full context."""

    def __init__(self, d_in=8, d=24, d_out=8, layers=3, kernel=5, mode="causal", seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.mode, self.kernel = mode, kernel
        self.inp, self.head = nn.Linear(d_in, d), nn.Linear(d, d_out)
        self.blocks = nn.ModuleList(Block(d, kernel, mode) for _ in range(layers))

    def forward(self, x, chunk=0, left=-1):
        size = x.shape[-2]
        chunk = chunk if chunk > 0 else size
        att = torch.as_tensor(chunk_mask(size, chunk, left))
        conv = torch.as_tensor(conv_reads(size, self.kernel, self.mode, chunk))
        x = self.inp(x)
        for b in self.blocks:
            x = x + b.attend(x, x, att)
            x = x + b.convolve(x, conv)
            x = x + b.feed(x)
        return self.head(x)
