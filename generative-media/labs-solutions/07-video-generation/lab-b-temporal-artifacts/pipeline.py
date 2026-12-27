"""Provided: synthetic clips and a simulated text-to-video job. Nothing here is a real model.

A clip is a fixed blocky background with one bright square that moves through a lane of rows.
The simulated denoiser draws the right scene but gets brightness slightly wrong. Its only
state is a brightness level. Extension estimates that level from the frames it is
conditioned on, so whatever happened to those frames is copied into the next call.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

import toy_vae

SIDE, SQUARE, LANE, PERIOD = 32, 12, slice(10, 22), 64


@dataclass(frozen=True)
class Job:
    frames: int = 49           # requested frames, 1 + k * 4
    fc: int = 49               # frames per denoiser call
    fo: int = 9                # frames shared with the previous call, 1 <= fo < fc
    path: str = "none"         # what conditioning frames go through: a key of PATHS
    blend: bool = False        # cross-fade the shared frames instead of keeping the old ones
    flicker: float = 0.0       # std of independent brightness noise per generated frame
    chunk: int | None = None   # latent frames per decode chunk; None decodes all at once
    tile: int | None = None    # latent columns per decode tile; None uses no tiles
    content: str = "passing"   # "passing": the square crosses, leaves, returns. "still": it stays.
    seed: int = 0


PATHS = {
    "none": lambda x: x,
    "8bit": lambda x: np.floor(x * 255) / 255,             # float to uint8 by truncation, and back
    "low_contrast": lambda x: 0.5 + 0.9 * (x - 0.5),       # a re-encode that loses contrast
}


@lru_cache(maxsize=16)
def scene(content: str, frames: int):
    """(clean video, background (H, W), static mask (H, W)). Do not modify the arrays."""
    tex = np.random.default_rng(5).uniform(0.3, 0.5, (SIDE // 2, SIDE // 2))
    background = tex.repeat(2, 0).repeat(2, 1)
    video = np.repeat(background[None], frames, 0)
    for t in range(frames):
        x = 10 if content == "still" else t % PERIOD - SQUARE
        video[t, LANE, max(x, 0):max(x + SQUARE, 0)] = 0.9
    mask = np.ones((SIDE, SIDE), bool)
    mask[LANE] = False
    return video, background, mask


def generate(job: Job):
    """Frames from the simulated denoiser, before any autoencoder."""
    if not 1 <= job.fo < job.fc:
        raise ValueError("need 1 <= fo < fc")
    rng = np.random.default_rng(job.seed)
    stride = job.fc - job.fo
    room = job.frames + job.fc
    clean, background, mask = scene(job.content, room)
    out = clean + rng.normal(0, job.flicker, room)[:, None, None]
    start = stride
    while start + job.fo < job.frames:
        seen = PATHS[job.path](out[start:start + job.fo])
        level = (seen - background)[:, mask].mean()
        noise = rng.normal(0, job.flicker, job.fc)[:, None, None]
        new = clean[start:start + job.fc] + level + noise
        if job.blend:
            w = (np.arange(1, job.fo + 1) / (job.fo + 1))[:, None, None]
            out[start:start + job.fo] = (1 - w) * out[start:start + job.fo] + w * new[:job.fo]
        out[start + job.fo:start + job.fc] = new[job.fo:]
        start += stride
    return out[:job.frames]


def run(job: Job):
    """The whole job: generate, encode, decode with the job's chunk and tile settings."""
    return toy_vae.decode(toy_vae.encode(generate(job)), job.chunk, job.tile)


def vae_only(job: Job):
    """The clean clip through the same autoencoder settings. No denoiser, no extension."""
    return toy_vae.decode(toy_vae.encode(scene(job.content, job.frames)[0]), job.chunk, job.tile)
