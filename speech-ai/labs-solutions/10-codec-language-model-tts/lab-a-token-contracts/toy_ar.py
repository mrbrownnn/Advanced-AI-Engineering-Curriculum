"""Provided. Random-weight decoders with a KV cache. They produce no speech.

Only their cost structure matters: each step does fixed work (projections, feed-forward)
plus work that grows with the cached context (attention). ToyAR with head_steps > 0 also
runs a small denoising loop per step, like a per-frame diffusion head.
Times measured on these models are real, but they are times of these toys on your CPU.
"""
from __future__ import annotations

import numpy as np

MODELS = {
    "small": {"width": 192, "layers": 4, "head_steps": 0},
    "large": {"width": 320, "layers": 5, "head_steps": 0},
    "small+diffusion head": {"width": 192, "layers": 4, "head_steps": 10},
}


class ToyAR:
    def __init__(self, width: int, layers: int, head_steps: int = 0, max_context: int = 4096, seed: int = 0):
        rng = np.random.default_rng(seed)

        def weight(a, b):
            return (rng.standard_normal((a, b)) / np.sqrt(b)).astype(np.float32)

        self.width, self.head_steps, self.n = width, head_steps, 0
        self.layers = [(weight(width, width), weight(4 * width, width), weight(width, 4 * width))
                       for _ in range(layers)]
        self.keys = rng.standard_normal((layers, max_context, width)).astype(np.float32)
        self.values = rng.standard_normal((layers, max_context, width)).astype(np.float32)
        self.head = (weight(4 * width, width), weight(width, 4 * width))
        self.x0 = rng.standard_normal(width).astype(np.float32)
        self.x = self.x0

    def prefill(self, n: int) -> None:
        """Pretend that n positions are cached. The cache holds random content already."""
        self.n, self.x = n, self.x0

    def step(self) -> None:
        x = self.x
        for i, (query, up, down) in enumerate(self.layers):
            q = query @ x
            scores = self.keys[i, :self.n] @ q / np.sqrt(self.width) if self.n else np.zeros(0, np.float32)
            if self.n:
                w = np.exp(scores - scores.max())
                x = x + (w / w.sum()) @ self.values[i, :self.n]
            x = x + down @ np.maximum(up @ x, 0)
            x = x / np.sqrt(np.mean(x * x) + 1e-6)
            self.keys[i, self.n], self.values[i, self.n] = q, x
        for _ in range(self.head_steps):
            x = x + 0.1 * (self.head[1] @ np.tanh(self.head[0] @ x))
        self.x = x / np.sqrt(np.mean(x * x) + 1e-6)
        self.n += 1
