"""Streaming wrapper around a convolutional front end.

push() takes any number of new samples and returns the frames that became available, each
with its start time in ms. Audio that belongs to the next frame is kept between calls. Uses
your frontend.py for the arithmetic.
"""
from __future__ import annotations

import torch

from frontend import frame_count, receptive_field


class StreamingFrontEnd:
    def __init__(self, model, kernels, strides, sr: int = 16000):
        self.model, self.kernels, self.strides, self.sr = model, kernels, strides, sr
        self.field, self.jump = receptive_field(kernels, strides)
        self.buffer = torch.zeros(0)
        self.frames = 0

    @torch.no_grad()
    def push(self, chunk: torch.Tensor) -> list[tuple[float, torch.Tensor]]:
        self.buffer = torch.cat([self.buffer, chunk])
        ready = frame_count(len(self.buffer), self.kernels, self.strides)
        if ready == 0:
            return []
        features = self.model(self.buffer[None])[0]
        out = [(1000 * (self.frames + i) * self.jump / self.sr, features[i]) for i in range(ready)]
        self.frames += ready
        # Drop only what the emitted frames consumed. The rest can exceed one overlap.
        self.buffer = self.buffer[ready * self.jump:]
        return out
