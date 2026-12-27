"""A streaming FID service. Feature batches arrive from many workers and are not kept.

Per side it holds only running sums, so memory does not grow with the number of images.
Uses your frechet from quality.py.
"""
from __future__ import annotations

import numpy as np

from quality import frechet


class RunningStats:
    def __init__(self, dim: int):
        self.count = 0
        self.total = np.zeros(dim)
        self.outer = np.zeros((dim, dim))

    def update(self, batch) -> None:
        batch = np.asarray(batch, dtype=np.float64)
        self.count += len(batch)
        self.total += batch.sum(0)
        self.outer += batch.T @ batch

    def result(self):
        mean = self.total / self.count
        return mean, (self.outer - self.count * np.outer(mean, mean)) / (self.count - 1)


class FidService:
    def __init__(self, dim: int):
        self.sides = {"real": RunningStats(dim), "generated": RunningStats(dim)}

    def update(self, side: str, batch) -> None:
        self.sides[side].update(batch)

    def compute(self) -> float:
        return frechet(*self.sides["real"].result(), *self.sides["generated"].result())
