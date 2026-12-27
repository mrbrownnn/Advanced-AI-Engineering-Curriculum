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
    power = np.mean(10 ** (band_levels_db(x) / 10), axis=1)
    hit = np.flatnonzero(10 * np.log10(power) > Q_PSD_DB + margin_db)
    return float(hit[-1] * rate / 512) if len(hit) else 0.0


def hole_fraction(x: np.ndarray, margin_db: float = 10.0) -> float:
    """Share of time-frequency cells of band_levels_db(x) below Q_PSD_DB + margin_db."""
    return float(np.mean(band_levels_db(x) < Q_PSD_DB + margin_db))


def compute_stats(x: np.ndarray, rate: int, header_seconds: float) -> Stats:
    """All statistics of one array.

    duration_ratio: duration implied by len(x) and rate, over header_seconds.
    clipped_fraction: share of samples at the int16 rails, x >= 32767/32768 or x <= -1.
    rms_dbfs: floored at -200.
    """
    return Stats(duration_ratio=len(x) / rate / header_seconds,
                 peak=float(np.abs(x).max()),
                 rms_dbfs=float(20 * np.log10(max(np.sqrt(np.mean(x ** 2)), 1e-10))),
                 clipped_fraction=float(np.mean((x >= 32767 / 32768) | (x <= -1))),
                 lufs=integrated_lufs(x, rate), bandwidth_hz=bandwidth_hz(x, rate),
                 hole_fraction=hole_fraction(x))


def violations(s: Stats, c: Contract) -> list[str]:
    """Names of the broken rules, in this order: "duration", "peak", "clipping", "level", "bandwidth", "holes".

    A value exactly at a limit passes. lufs = -inf breaks "level".
    """
    broken = {"duration": abs(s.duration_ratio - 1) > c.duration_tolerance,
              "peak": s.peak > c.max_peak,
              "clipping": s.clipped_fraction > c.max_clipped_fraction,
              "level": not c.lufs_range[0] <= s.lufs <= c.lufs_range[1],
              "bandwidth": s.bandwidth_hz < c.min_bandwidth_hz,
              "holes": c.max_hole_fraction is not None and s.hole_fraction > c.max_hole_fraction}
    return [name for name, bad in broken.items() if bad]


def first_divergence(old: list, new: list, x: np.ndarray, tolerance: float = 1e-4):
    """Replay one input through two pipelines and find the first stage whose outputs differ.

    old and new are lists of (stage name, function array -> array), with the same names in the
    same order (else ValueError). Each pipeline feeds on its own outputs. Outputs differ if the shapes
    differ or the largest absolute difference exceeds tolerance.
    Return (stage name, largest difference), with inf for a shape mismatch, or None.
    """
    if [n for n, _ in old] != [n for n, _ in new]:
        raise ValueError("the pipelines must have the same stages")
    a = b = x
    for (name, f), (_, g) in zip(old, new):
        a, b = f(a), g(b)
        diff = float("inf") if a.shape != b.shape else float(np.abs(a - b).max())
        if diff > tolerance:
            return name, diff
    return None


def stage_yields(hours: list[float]) -> list[float]:
    """Hours after each stage, raw first -> one yield per stage, then the total yield last."""
    return [b / a for a, b in zip(hours, hours[1:])] + [hours[-1] / hours[0]]
