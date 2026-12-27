"""Boundaries, artifact measurements, drift, and localisation (Lesson GM7.3). You write the TODOs.

Videos are (F, H, W). A static mask is a bool array (H, W), True where nothing moves.
A boundary is the index of the first frame (or column) after a seam.
"""
from __future__ import annotations

from dataclasses import replace
import math

import numpy as np

import pipeline
from toy_vae import CS, CT

SPIKE_LIMIT = 3.0        # a seam is present when its spike ratio is at least this
FLICKER_LIMIT = 5e-4     # flicker is present when the median frame difference exceeds this
DRIFT_LIMIT = 1e-3       # drift is present when |last call level - first call level| exceeds this


def calls(frames: int, fc: int, fo: int) -> int:
    """Denoiser calls for `frames` output frames."""
    return 1 + max(0, math.ceil((frames - fc) / (fc - fo)))


def extension_boundaries(frames: int, fc: int, fo: int) -> list[int]:
    """First new pixel frame of the second, third, ... call."""
    return [fc + i * (fc - fo) for i in range(calls(frames, fc, fo) - 1)]


def decode_boundaries(frames: int, chunk: int | None, ct: int = CT) -> list[int]:
    """First pixel frame of the second, third, ... decode chunk. chunk counts latent frames.

    None, or a chunk that covers the clip, has no boundary. Compute them from the
    settings. Never read them off a plot.
    """
    if chunk is None:
        return []
    return [1 + (a - 1) * ct for a in range(chunk, 1 + (frames - 1) // ct, chunk)]


def tile_boundaries(width: int, tile: int | None, cs: int = CS) -> list[int]:
    """First pixel column of the second, third, ... tile. tile counts latent columns."""
    return [] if tile is None else list(range(tile * cs, width, tile * cs))


def frame_diff(video, mask):
    """d[t] = mean absolute difference between frames t and t - 1 over masked pixels. d[0] = 0."""
    x = video[:, mask]
    return np.concatenate([[0.0], np.abs(np.diff(x, axis=0)).mean(1)])


def column_diff(video, reference, mask):
    """Same idea across the width, on the error video - reference averaged over time.

    c[x] = mean over rows of |error[:, x] - error[:, x - 1]|, c[0] = 0. Use only rows
    whose pixels are all static.
    """
    error = (video - reference).mean(0)[mask.all(1)]
    return np.concatenate([[0.0], np.abs(np.diff(error, axis=1)).mean(0)])


def spike_ratio(curve, boundaries, floor: float = 1e-4) -> float:
    """Mean of the curve at the boundaries over the median of the other points.

    Index 0 has no predecessor, so leave it out. Use `floor` when the median is smaller.
    nan when there is no boundary.
    """
    if not len(boundaries):
        return float("nan")
    rest = np.delete(curve, [0, *boundaries])
    return float(np.mean(curve[list(boundaries)]) / max(np.median(rest), floor))


def call_levels(video, background, mask, boundaries):
    """Mean brightness error on static pixels for the new frames of each call, one value per call."""
    error = (video - background)[:, mask].mean(1)
    return np.array([part.mean() for part in np.split(error, list(boundaries))])


def drift_terms(levels) -> tuple[float, float]:
    """(b, sigma) of the drift model, from levels of shape (seeds, calls).

    b is the mean change per boundary. sigma is the standard deviation (ddof = 1) of the
    per-boundary changes over all seeds and boundaries.
    """
    steps = np.diff(levels, axis=1)
    return float(steps.mean()), float(steps.std(ddof=1))


def predicted_drift(n_calls: int, b: float, sigma: float) -> tuple[float, float]:
    """(bias part, random part) of the drift after n_calls calls, as in Lesson GM7.3."""
    return (n_calls - 1) * b, sigma * math.sqrt(n_calls - 1)


def growth_ratio(mean_levels) -> float:
    """Drift at the last call over drift at the middle call, both from the first call.

    Expects an odd number of calls, so that the middle call has half of the boundaries.
    Linear drift gives 2. Drift that settles gives less.
    """
    d = np.asarray(mean_levels) - mean_levels[0]
    return float(d[-1] / d[len(d) // 2])


def localize(job: pipeline.Job) -> set[str]:
    """Which stages of this job cause an artifact: "decode chunk", "decode tile", "denoiser",
    "extension".

    A stage is guilty if its artifact remains when no other stage can act. Decode: use
    vae_only. Denoiser: one joint call, plain decode, median frame difference against
    FLICKER_LIMIT. Extension: no flicker, plain decode, level of the last call against the
    first. Two stages can share the same boundaries, and a cross-fade hides spikes, so an
    aligned spike in the full output is not enough either way.
    """
    clean, background, mask = pipeline.scene(job.content, job.frames)
    found, decoded = set(), pipeline.vae_only(job)
    if spike_ratio(frame_diff(decoded, mask), decode_boundaries(job.frames, job.chunk)) >= SPIKE_LIMIT:
        found.add("decode chunk")
    seams = tile_boundaries(clean.shape[2], job.tile)
    if spike_ratio(column_diff(decoded, clean, mask), seams) >= SPIKE_LIMIT:
        found.add("decode tile")
    plain = replace(job, chunk=None, tile=None)
    joint = pipeline.run(replace(plain, fc=max(job.frames, job.fo + 1)))
    if np.median(frame_diff(joint, mask)[1:]) > FLICKER_LIMIT:
        found.add("denoiser")
    longer = pipeline.run(replace(plain, flicker=0.0))
    levels = call_levels(longer, background, mask, extension_boundaries(job.frames, job.fc, job.fo))
    if abs(levels[-1] - levels[0]) > DRIFT_LIMIT:
        found.add("extension")
    return found
