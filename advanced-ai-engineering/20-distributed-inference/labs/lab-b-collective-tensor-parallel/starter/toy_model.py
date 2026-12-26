"""Provided. One decode step of a small random decoder, on one rank or tensor-parallel.

Attention uses fewer KV heads than query heads (Lesson 1.3). The MLP is gated: down(silu(gate) * up).
There is no training and no text: only the shapes and the communication pattern matter.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from tp_layers import ColumnParallelLinear, RowParallelLinear, shard_range


@dataclass(frozen=True)
class Shape:
    layers: int = 3
    d_model: int = 64
    query_heads: int = 8
    kv_heads: int = 4
    mlp: int = 128
    past: int = 12          # tokens already in the KV cache
    batch: int = 5          # sequences; one new token each


def make_weights(s: Shape, seed: int, dtype=torch.float64) -> list[dict]:
    g = torch.Generator().manual_seed(seed)

    def rand(*shape, scale):
        return torch.randn(*shape, generator=g, dtype=dtype) * scale
    head, d = s.d_model // s.query_heads, s.d_model
    scale = d ** -0.5
    return [{"q": rand(d, d, scale=scale), "k": rand(s.kv_heads * head, d, scale=scale),
             "v": rand(s.kv_heads * head, d, scale=scale), "o": rand(d, d, scale=scale),
             "gate": rand(s.mlp, d, scale=scale), "up": rand(s.mlp, d, scale=scale),
             "down": rand(d, s.mlp, scale=scale), "q_bias": rand(d, scale=0.1), "down_bias": rand(d, scale=0.1),
             "past_k": rand(s.batch, s.kv_heads, s.past, head, scale=1.0),
             "past_v": rand(s.batch, s.kv_heads, s.past, head, scale=1.0)} for _ in range(s.layers)]


def attention(q, k, v, past_k, past_v, head):
    """q: (batch, heads*head). Works on all heads or on one rank's heads. Returns the same shape as q."""
    b = q.shape[0]
    q = q.view(b, -1, 1, head)
    k = torch.cat([past_k, k.view(b, -1, 1, head)], dim=2)
    v = torch.cat([past_v, v.view(b, -1, 1, head)], dim=2)
    repeat = q.shape[1] // k.shape[1]
    k, v = k.repeat_interleave(repeat, 1), v.repeat_interleave(repeat, 1)
    p = torch.softmax(q @ k.transpose(-1, -2) / head ** 0.5, dim=-1)
    return (p @ v).reshape(b, -1)


def norm(x):
    return x / x.pow(2).mean(-1, keepdim=True).sqrt()


def full_step(s: Shape, weights, x):
    """The oracle: no sharding and no group."""
    head = s.d_model // s.query_heads
    for w in weights:
        h = norm(x)
        a = attention(h @ w["q"].T + w["q_bias"], h @ w["k"].T, h @ w["v"].T, w["past_k"], w["past_v"], head)
        x = x + a @ w["o"].T
        h = norm(x)
        x = x + (torch.nn.functional.silu(h @ w["gate"].T) * (h @ w["up"].T)) @ w["down"].T + w["down_bias"]
    return x


class ParallelModel:
    """The same step from your layers. Each rank holds 1/size of the weights and of the KV cache."""

    def __init__(self, s: Shape, weights, group):
        self.head = s.d_model // s.query_heads
        shard_range(s.query_heads, group.size, group.rank)      # must split
        kv = shard_range(s.kv_heads, group.size, group.rank)    # must split too
        self.layers = [{
            "q": ColumnParallelLinear(w["q"], w["q_bias"], group), "k": ColumnParallelLinear(w["k"], None, group),
            "v": ColumnParallelLinear(w["v"], None, group), "o": RowParallelLinear(w["o"], None, group),
            "gate": ColumnParallelLinear(w["gate"], None, group), "up": ColumnParallelLinear(w["up"], None, group),
            "down": RowParallelLinear(w["down"], w["down_bias"], group),
            "past_k": w["past_k"][:, kv].clone(), "past_v": w["past_v"][:, kv].clone()} for w in weights]

    def step(self, x):
        for m in self.layers:
            h = norm(x)
            x = x + m["o"](attention(m["q"](h), m["k"](h), m["v"](h), m["past_k"], m["past_v"], self.head))
            h = norm(x)
            x = x + m["down"](torch.nn.functional.silu(m["gate"](h)) * m["up"](h))
        return x
