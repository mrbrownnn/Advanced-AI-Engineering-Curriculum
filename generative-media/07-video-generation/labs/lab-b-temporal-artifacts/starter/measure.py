"""Boundaries, artifact measurements, drift, and localisation (Lesson GM7.3). You write the TODOs.

Videos are (F, H, W). A static mask is a bool array (H, W), True where nothing moves.
A boundary is the index of the first frame (or column) after a seam.
"""
from __future__ import annotations

from dataclasses import replace  # noqa: F401
import math  # noqa: F401

import numpy as np  # noqa: F401

import pipeline
from toy_vae import CS, CT

SPIKE_LIMIT = 3.0        # a seam is present when its spike ratio is at least this
FLICKER_LIMIT = 5e-4     # flicker is present when the median frame difference exceeds this
DRIFT_LIMIT = 1e-3       # drift is present when |last call level - first call level| exceeds this


def calls(frames: int, fc: int, fo: int) -> int:
    """Denoiser calls for `frames` output frames."""
    raise NotImplementedError("HINT: how many new frames does a later call add? What must a one-frame request return?")


def extension_boundaries(frames: int, fc: int, fo: int) -> list[int]:
    """First new pixel frame of the second, third, ... call."""
    raise NotImplementedError("HINT: the first call ends at fc. Then the new frames per call repeat.")


def decode_boundaries(frames: int, chunk: int | None, ct: int = CT) -> list[int]:
    """First pixel frame of the second, third, ... decode chunk. chunk counts latent frames.

    None, or a chunk that covers the clip, has no boundary. Compute them from the
    settings. Never read them off a plot.
    """
    raise NotImplementedError("HINT: list the latent index where each chunk starts, then ask which pixel frame that latent starts at.")


def tile_boundaries(width: int, tile: int | None, cs: int = CS) -> list[int]:
    """First pixel column of the second, third, ... tile. tile counts latent columns."""
    raise NotImplementedError("HINT: convert latent columns to pixel columns.")


def frame_diff(video, mask):
    """d[t] = mean absolute difference between frames t and t - 1 over masked pixels. d[0] = 0."""
    raise NotImplementedError("HINT: select the static pixels first, then compare neighbours in time.")


def column_diff(video, reference, mask):
    """Same idea across the width, on the error video - reference averaged over time.

    c[x] = mean over rows of |error[:, x] - error[:, x - 1]|, c[0] = 0. Use only rows
    whose pixels are all static.
    """
    raise NotImplementedError("HINT: remove the picture, average over time, keep static rows, then compare neighbours across.")


def spike_ratio(curve, boundaries, floor: float = 1e-4) -> float:
    """Mean of the curve at the boundaries over the median of the other points.

    Index 0 has no predecessor, so leave it out. Use `floor` when the median is smaller.
    nan when there is no boundary.
    """
    raise NotImplementedError("HINT: why a median, and why must the boundaries be left out of it?")


def call_levels(video, background, mask, boundaries):
    """Mean brightness error on static pixels for the new frames of each call, one value per call."""
    raise NotImplementedError("HINT: one error value per frame, then one mean per call.")


def drift_terms(levels) -> tuple[float, float]:
    """(b, sigma) of the drift model, from levels of shape (seeds, calls).

    b is the mean change per boundary. sigma is the standard deviation (ddof = 1) of the
    per-boundary changes over all seeds and boundaries.
    """
    raise NotImplementedError("HINT: look at the change per boundary, not at the level.")


def predicted_drift(n_calls: int, b: float, sigma: float) -> tuple[float, float]:
    """(bias part, random part) of the drift after n_calls calls, as in Lesson GM7.3."""
    raise NotImplementedError("HINT: count boundaries, not calls. Bias adds; independent errors add in variance.")


def growth_ratio(mean_levels) -> float:
    """Drift at the last call over drift at the middle call, both from the first call.

    Expects an odd number of calls, so that the middle call has half of the boundaries.
    Linear drift gives 2. Drift that settles gives less.
    """
    raise NotImplementedError("HINT: compare the drift at all boundaries with the drift at half of them.")


def localize(job: pipeline.Job) -> set[str]:
    """Which stages of this job cause an artifact: "decode chunk", "decode tile", "denoiser",
    "extension".

    A stage is guilty if its artifact remains when no other stage can act. Decode: use
    vae_only. Denoiser: one joint call, plain decode, median frame difference against
    FLICKER_LIMIT. Extension: no flicker, plain decode, level of the last call against the
    first. Two stages can share the same boundaries, and a cross-fade hides spikes, so an
    aligned spike in the full output is not enough either way.
    """
    raise NotImplementedError("HINT: for each stage, build the job in which only that stage can act.")
