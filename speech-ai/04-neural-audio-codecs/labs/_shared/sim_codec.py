"""A stand-in for a codec: real framing and real code tensors, meaningless code values.

SimCodec downsamples a waveform stage by stage, as a strided encoder does, and each stage
pads its input on the right. Then it turns each frame into integers. Use it to check
shapes and frame counts. It says nothing about audio quality.
"""
import numpy as np


class SimCodec:
    def __init__(self, card, seed=0):
        self.card = card
        self.weights = np.random.default_rng(seed).normal(size=(card.trained_levels, 4)) * 1e3

    def encode(self, wave, levels=None):
        """wave: [samples]. Returns codes [1, levels, frames]."""
        levels = self.card.served_levels if levels is None else levels
        if not 1 <= levels <= self.card.trained_levels:
            raise ValueError(f"{self.card.name} has {self.card.trained_levels} trained levels, asked for {levels}")
        x = np.asarray(wave, dtype=float)
        x = np.stack([x, x ** 2, np.abs(x), np.cos(3 * x)])
        for stride in (*self.card.strides, self.card.extra_downsample):
            pad = -x.shape[1] % stride
            x = np.pad(x, ((0, 0), (0, pad))).reshape(4, -1, stride).mean(axis=2)
        return (np.floor(self.weights[:levels] @ x).astype(int) % self.card.codebook_size)[None]
