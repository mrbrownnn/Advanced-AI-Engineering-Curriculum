"""A streaming decoder that keeps only a few latent frames in memory.

Chunked decoding pulses because each chunk has its own normalisation mean. This version
takes the mean once, over all latents, and passes it to every window. Each window starts
with one latent frame of context from the previous chunk, whose frames are then dropped.
The result is meant to be the same as decoding everything at once.
"""
from __future__ import annotations

import numpy as np

import toy_vae
from toy_vae import CT

CONTEXT = 1          # latent frames of context; the decoder looks back this far


def stream_decode(z, chunk: int):
    """Yield decoded frames chunk by chunk, `chunk` latent frames at a time."""
    mean = z.mean()
    for a in range(0, len(z), chunk):
        if a == 0:
            yield toy_vae.decode_window(z[:chunk], mean)
            continue
        new = len(z[a:a + chunk])
        frames = toy_vae.decode_window(z[a - CONTEXT:a + chunk], mean)
        skip = 1 + (CONTEXT - 1) * CT     # the first context latent decodes to one frame
        yield frames[skip:skip + new * CT]


def decode_streaming(z, chunk: int):
    """All frames of stream_decode as one array (F, H, W)."""
    return np.concatenate(list(stream_decode(z, chunk)))
