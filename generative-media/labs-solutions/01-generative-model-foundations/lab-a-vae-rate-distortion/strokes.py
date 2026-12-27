"""Synthetic 8x8 binary images of one pen stroke. Provided.

Each image has four real factors: centre row, centre column, angle, and length. Every
pixel then flips with probability FLIP. The flips cannot be predicted from anything, so
they set a floor on the reconstruction term: about 64 * H(0.02) = 6.3 nats per image.
"""
from __future__ import annotations

import numpy as np
import torch

SIDE = 8
PIXELS = SIDE * SIDE
FLIP = 0.02


def strokes(n: int, seed: int) -> torch.Tensor:
    """n images as a float tensor of 0s and 1s, shape (n, 64), row by row."""
    rng = np.random.default_rng(seed)
    centre = rng.uniform(2.0, 5.0, (n, 1, 2))
    angle = rng.uniform(0.0, np.pi, n)
    half = rng.uniform(1.5, 3.5, (n, 1))
    way = np.stack([np.sin(angle), np.cos(angle)], 1)[:, None, :]
    grid = np.stack(np.meshgrid(np.arange(SIDE), np.arange(SIDE), indexing="ij"), -1).reshape(1, PIXELS, 2)
    offset = grid - centre
    along = np.clip((offset * way).sum(-1), -half, half)
    distance = np.linalg.norm(offset - along[..., None] * way, axis=-1)
    image = (distance < 0.75) ^ (rng.random((n, PIXELS)) < FLIP)
    return torch.tensor(image, dtype=torch.float32)


def show(images: torch.Tensor) -> str:
    """Images side by side as text."""
    grids = (images.reshape(-1, SIDE, SIDE) > 0.5).tolist()
    return "\n".join("   ".join("".join("#" if v else "." for v in g[r]) for g in grids) for r in range(SIDE))
