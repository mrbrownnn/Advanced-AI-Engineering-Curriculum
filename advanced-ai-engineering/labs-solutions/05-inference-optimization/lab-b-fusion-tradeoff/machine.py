"""Provided. A toy device that runs a grid of program instances. Not part of the exercise.

It copies the shape of a Triton kernel: each instance gets a program id (ctx.pid),
computes offsets, loads under a mask, transforms, and stores under a mask. It is a
teaching simulator. It counts work; it does not predict the time of any real GPU.
"""
from __future__ import annotations

import numpy as np

LINE_BYTES = 64


class OutOfBounds(Exception):
    """An unmasked lane touched memory outside its buffer."""


class Buffer:
    """n logical elements stored every `stride` slots of `data`."""

    def __init__(self, data: np.ndarray, stride: int = 1):
        self.data, self.stride = data, stride

    @property
    def n(self) -> int:
        return -(-len(self.data) // self.stride)

    def values(self) -> np.ndarray:
        return self.data[:: self.stride]


class Context:
    def __init__(self, machine, pid):
        self.machine, self.pid = machine, pid

    def _slots(self, buf, offsets, mask):
        """offsets are PHYSICAL slots: logical index times stride."""
        offsets = np.asarray(offsets)
        mask = np.ones(len(offsets), bool) if mask is None else np.asarray(mask)
        slots = offsets[mask]
        if len(slots) and (slots.min() < 0 or slots.max() >= len(buf.data)):
            raise OutOfBounds(f"pid {self.pid}: slot {slots.max()} of a buffer with {len(buf.data)} slots")
        lines = len(np.unique(slots * buf.data.itemsize // LINE_BYTES))
        return mask, slots, len(slots) * buf.data.itemsize, lines * LINE_BYTES

    def load(self, buf: Buffer, offsets, mask=None, other=0.0) -> np.ndarray:
        mask, slots, useful, moved = self._slots(buf, offsets, mask)
        out = np.full(len(mask), other, dtype=buf.data.dtype)
        out[mask] = buf.data[slots]
        self.machine.useful_bytes += useful
        self.machine.line_bytes += moved
        return out

    def store(self, buf: Buffer, offsets, values, mask=None) -> None:
        mask, slots, useful, moved = self._slots(buf, offsets, mask)
        buf.data[slots] = np.asarray(values)[mask]
        self.machine.useful_bytes += useful
        self.machine.line_bytes += moved


class Machine:
    """Counters: launches, instances, compiles, useful_bytes, line_bytes, lanes.

    useful_bytes counts elements touched; line_bytes counts whole 64-byte lines.
    A kernel is compiled once per (kernel, dtype, meta-parameters).
    """

    def __init__(self):
        self.launches = self.instances = self.compiles = 0
        self.useful_bytes = self.line_bytes = self.lanes = 0
        self._compiled = set()

    def launch(self, kernel, grid: int, *buffers: Buffer, args=(), BLOCK: int) -> None:
        key = (kernel.__name__, buffers[0].data.dtype.str, BLOCK)
        if key not in self._compiled:
            self._compiled.add(key)
            self.compiles += 1
        self.launches += 1
        self.instances += grid
        self.lanes += grid * BLOCK
        for pid in range(grid):
            kernel(Context(self, pid), *buffers, *args, BLOCK=BLOCK)
