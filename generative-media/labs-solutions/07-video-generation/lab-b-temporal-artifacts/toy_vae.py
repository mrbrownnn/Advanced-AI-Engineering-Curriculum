"""Provided: a toy causal video autoencoder with no learned weights. Videos are (F, H, W).

Time: the first frame gets its own latent frame; each later group of CT frames is stored as
its last frame. The decoder interpolates between neighbouring latent frames, so it needs
one latent frame of context. Space: CS x CS average pooling and nearest upsampling.

The decoder also has one normalisation step. It pulls brightness toward the training mean,
using the mean of the latents it was given. Decoding everything at once gives one mean.
Decoding in temporal chunks or in spatial tiles gives each piece its own mean. The
temporal context is carried across chunks, so the mean is the only difference.
"""
from __future__ import annotations

import numpy as np

CT, CS = 4, 2
TRAIN_MEAN, STRENGTH = 0.45, 0.2


def encode(video):
    """(F, H, W) -> latents (T, H / CS, W / CS). F must be 1 + k * CT."""
    f, h, w = video.shape
    if (f - 1) % CT:
        raise ValueError(f"{f} frames do not fit 1 + k * {CT}")
    return video[::CT].reshape(-1, h // CS, CS, w // CS, CS).mean((2, 4))


def offset(mean):
    """Brightness that the normalisation step adds, given the mean of its input."""
    return STRENGTH * (TRAIN_MEAN - mean)


def upsample(frames):
    return frames.repeat(CS, 1).repeat(CS, 2)


def decode_window(z, mean):
    """Decode latents z (k, h, w) as one piece, with the given normalisation mean.

    The first latent frame gives one frame. Each later one gives CT frames, which run from
    just after the previous latent frame up to and including itself: 1 + (k - 1) * CT frames.
    """
    ramp = (np.arange(1, CT + 1) / CT)[None, :, None, None]
    steps = z[:-1, None] * (1 - ramp) + z[1:, None] * ramp
    frames = np.concatenate([z[:1], steps.reshape(-1, *z.shape[1:])])
    return upsample(frames + offset(mean))


def decode(z, chunk=None, tile=None):
    """Decode all latents. chunk: latent frames per temporal chunk. tile: latent columns per tile."""
    chunk, tile = chunk or len(z), tile or z.shape[2]
    shift = np.zeros_like(z)
    for a in range(0, len(z), chunk):
        for b in range(0, z.shape[2], tile):
            part = np.s_[a:a + chunk, :, b:b + tile]
            shift[part] = offset(z[part].mean())
    per_frame = shift.repeat([1] + [CT] * (len(z) - 1), 0)
    return decode_window(z, TRAIN_MEAN) + upsample(per_frame)
