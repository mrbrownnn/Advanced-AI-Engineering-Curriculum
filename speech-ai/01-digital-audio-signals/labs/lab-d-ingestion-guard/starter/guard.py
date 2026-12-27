"""The ingestion guard and the replay tool (Lessons 1.4 and 1.6). You write the TODOs.

The guard sees only the array and two header facts. It must not use labels or clean copies.
Uses integrated_lufs from your LAB C.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal

from loudness import integrated_lufs

Q_PSD_DB = 10 * np.log10(2 ** -30 / 12)     # power of 16-bit rounding noise, dBFS: the emptiest band a file can have


@dataclass(frozen=True)
class Contract:
    rate: int = 16000
    duration_tolerance: float = 0.01            # relative
    max_peak: float = 1.0
    max_clipped_fraction: float = 1e-4
    lufs_range: tuple = (-33.0, -18.0)
    min_bandwidth_hz: float = 7000.0
    max_hole_fraction: float | None = None      # None: rule off (it is not on the §06 list)


@dataclass(frozen=True)
class Stats:
    duration_ratio: float
    peak: float
    rms_dbfs: float
    clipped_fraction: float
    lufs: float
    bandwidth_hz: float
    hole_fraction: float


def band_levels_db(x: np.ndarray) -> np.ndarray:
    """Power [257 bins, frames] in dB; white noise of RMS r reads about 20 log10(r) in every bin. Provided."""
    w = np.hanning(512)
    f = np.lib.stride_tricks.sliding_window_view(x, 512)[::256] * w
    return 10 * np.log10(np.maximum(np.abs(np.fft.rfft(f)).T ** 2 / np.sum(w ** 2), 1e-20))


def bandwidth_hz(x: np.ndarray, rate: int, margin_db: float = 10.0) -> float:
    """Highest bin frequency whose time-averaged power exceeds Q_PSD_DB + margin_db.

    Average powers over frames, not dB. 0.0 if no bin qualifies. Any content counts,
    including microphone noise: the question is whether the band exists, not whether it is speech.
    """
    raise NotImplementedError("HINT: average over time first, then look for the last bin above the threshold.")


def hole_fraction(x: np.ndarray, margin_db: float = 10.0) -> float:
    """Share of time-frequency cells of band_levels_db(x) below Q_PSD_DB + margin_db."""
    raise NotImplementedError("HINT: one comparison and one mean.")


def compute_stats(x: np.ndarray, rate: int, header_seconds: float) -> Stats:
    """All statistics of one array.

    duration_ratio: duration implied by len(x) and rate, over header_seconds.
    clipped_fraction: share of samples at the int16 rails, x >= 32767/32768 or x <= -1.
    rms_dbfs: floored at -200.
    """
    raise NotImplementedError("HINT: one line per field. The contract names every denominator.")


def violations(s: Stats, c: Contract) -> list[str]:
    """Names of the broken rules, in this order: "duration", "peak", "clipping", "level", "bandwidth", "holes".

    A value exactly at a limit passes. lufs = -inf breaks "level".
    """
    raise NotImplementedError("HINT: write one condition per rule and keep the order.")


def first_divergence(old: list, new: list, x: np.ndarray, tolerance: float = 1e-4):
    """Replay one input through two pipelines and find the first stage whose outputs differ.

    old and new are lists of (stage name, function array -> array), with the same names in the
    same order (else ValueError). Each pipeline feeds on its own outputs. Outputs differ if the shapes
    differ or the largest absolute difference exceeds tolerance.
    Return (stage name, largest difference), with inf for a shape mismatch, or None.
    """
    raise NotImplementedError("HINT: run both pipelines side by side and compare after every stage.")


def stage_yields(hours: list[float]) -> list[float]:
    """Hours after each stage, raw first -> one yield per stage, then the total yield last."""
    raise NotImplementedError("HINT: each stage has its own denominator. The total uses the raw hours.")
