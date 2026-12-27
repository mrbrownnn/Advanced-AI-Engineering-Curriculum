"""Chunk-by-chunk inference for the toy encoder, with caches instead of the whole past.

`step(frames)` takes one chunk, shape (chunk, d_in), and returns its outputs. The caches hold
what later chunks still need, so the cost of a step does not grow with the length of the stream.
"""
from __future__ import annotations

import torch

from masks import chunk_mask, conv_reads


class StreamingEncoder:
    def __init__(self, model, chunk, left=-1):
        if model.mode != "causal":
            raise ValueError("streaming needs a causal convolution")
        self.model, self.chunk, self.left = model, chunk, left
        self.att_cache = [None] * len(model.blocks)      # attention inputs of the visible past chunks
        self.conv_cache = [None] * len(model.blocks)     # the last kernel - 1 convolution inputs

    @staticmethod
    def _extend(cache, x):
        return x if cache is None else torch.cat([cache, x])

    @torch.no_grad()
    def step(self, frames):
        x, keep = self.model.inp(frames), self.model.kernel - 1
        for n, block in enumerate(self.model.blocks):
            context = self._extend(self.att_cache[n], x)
            past = len(context) - len(x)
            reads = torch.as_tensor(chunk_mask(len(context), self.chunk, self.left))[past:]
            h = x + block.attend(x, context, reads, past)
            wide = self._extend(self.conv_cache[n], h)
            reads = torch.as_tensor(conv_reads(len(wide), self.model.kernel, "causal", self.chunk))
            y = h + block.convolve(wide, reads)[-len(h):]
            self.att_cache[n] = context if self.left < 0 else context[len(context) - self.left * self.chunk:]
            self.conv_cache[n] = self._extend(self.conv_cache[n], x)[-keep:]
            x = y + block.feed(y)
        return self.model.head(x)
