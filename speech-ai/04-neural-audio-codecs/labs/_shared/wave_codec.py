"""A toy encoder from waveform to RVQ codes: 16 kHz, hop 320 samples, 50 frames per second.

Each frame looks at its neighbours: the analysis window is longer than the hop, and a
filter spans two frames on each side. Audio outside the given array counts as silence.
"""
import numpy as np
import torch

from fit import fit_rvq
from quantizers import rvq_encode
from synth import HOP as MEL_HOP, log_mel

HOP = 2 * MEL_HOP
KERNEL = np.array([0.1, 0.2, 0.4, 0.2, 0.1])


class ToyWaveCodec:
    def __init__(self, waves, size=64, levels=4, normalise=False):
        """normalise: scale every array passed to encode() to the same loudness."""
        self.normalise = normalise
        x = torch.cat([self._features(w) for w in waves])
        self.centre = x.mean(0)
        self.books = fit_rvq(x - self.centre, size, levels)

    def _features(self, wave):
        if self.normalise:
            wave = 0.1 * wave / (np.sqrt(np.mean(wave ** 2)) + 1e-8)
        wave = np.pad(wave, (0, -len(wave) % HOP))
        mel = log_mel(wave)
        frames = mel.reshape(-1, 2, mel.shape[1]).mean(1)
        silence = np.full((2, mel.shape[1]), -50.0)
        padded = np.concatenate([silence, frames, silence])
        out = sum(k * padded[i:len(padded) - 4 + i] for i, k in enumerate(KERNEL))
        return torch.tensor(out, dtype=torch.float32)

    def encode(self, wave):
        """[samples] -> codes [ceil(samples / HOP), levels]."""
        return rvq_encode(self._features(wave) - self.centre, self.books).numpy()
