"""A streaming FID service. Feature batches arrive from many workers and are not kept.

Per side it holds only running sums, so memory does not grow with the number of images.
Uses your frechet from quality.py.
"""
from __future__ import annotations

import numpy as np

from quality import frechet


class RunningStats:
    def __init__(self, dim: int):
        self.count = self.batches = 0
        self.total = np.zeros(dim)
        self.scatter = np.zeros((dim, dim))

    def update(self, batch) -> None:
        batch = np.asarray(batch, dtype=np.float64)
        centered = batch - batch.mean(0)
        self.count += len(batch)
        self.batches += 1
        self.total += batch.sum(0)
        self.scatter += centered.T @ centered

    def result(self):
        return self.total / self.count, self.scatter / (self.count - self.batches)


class FidService:
    def __init__(self, dim: int):
        self.sides = {"real": RunningStats(dim), "generated": RunningStats(dim)}

    def update(self, side: str, batch) -> None:
        self.sides[side].update(batch)

    def compute(self) -> float:
        return frechet(*self.sides["real"].result(), *self.sides["generated"].result())
