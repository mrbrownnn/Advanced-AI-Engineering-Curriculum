"""Batches of reflow pairs held in memory.

Each epoch visits every pair at most once. The buffer is reshuffled between epochs, and a
last partial batch is dropped. A seed makes the order reproducible.
"""
from __future__ import annotations

import torch


class PairBuffer:
    def __init__(self, z0: torch.Tensor, z1: torch.Tensor, batch: int, seed: int = 0):
        if len(z0) != len(z1) or batch > len(z0):
            raise ValueError("need equally many starts and ends, and at least one full batch")
        self.z0, self.z1, self.batch = z0, z1, batch
        self.gen = torch.Generator().manual_seed(seed)
        self.position = self.epoch = 0

    def _shuffled(self, x: torch.Tensor) -> torch.Tensor:
        return x[torch.randperm(len(x), generator=self.gen)]

    def _reshuffle(self) -> None:
        self.z0, self.z1 = self._shuffled(self.z0), self._shuffled(self.z1)
        self.position, self.epoch = 0, self.epoch + 1

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.position + self.batch > len(self.z0):
            self._reshuffle()
        rows = slice(self.position, self.position + self.batch)
        self.position += self.batch
        return self.z0[rows], self.z1[rows]
