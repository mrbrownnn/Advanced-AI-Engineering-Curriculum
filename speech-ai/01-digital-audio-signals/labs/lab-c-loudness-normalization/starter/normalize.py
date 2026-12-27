"""A loudness step that never clips silently (Lesson 1.5). You write the TODOs."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from loudness import integrated_lufs, rms_dbfs, true_peak_dbtp


@dataclass(frozen=True)
class Report:
    measured_lufs: float
    requested_db: float         # target - measured; 0 if the input has no measurable loudness
    applied_db: float           # constant gain that was really applied before any limiter
    output_lufs: float
    output_dbtp: float
    would_clip: int             # samples with |x * requested gain| >= 1: what a naive step destroys
    action: str                 # "none", "gain", "capped", "limited", or "unmeasurable"


def limit(x: np.ndarray, fs: int, ceiling: float, window_s: float = 0.005) -> np.ndarray:
    """Look-ahead limiter: return x * g with |x * g| <= ceiling (linear) and a smooth gain g <= 1.

    1. needed[n] = min(1, ceiling / |x[n]|).
    2. Sliding minimum of `needed` over an odd window of about window_s, centred on n.
    3. Moving average of that minimum over the same window. Every value in the average already
       accounts for sample n, so the bound still holds.
    Use mode="nearest" at the edges. A signal that never exceeds the ceiling is returned unchanged.
    """
    raise NotImplementedError("HINT: three array operations. Think about why the average cannot undo the minimum.")


def normalize(x: np.ndarray, fs: int, target_lufs: float, ceiling_dbtp: float = -1.0,
              limiter: bool = False) -> tuple[np.ndarray, Report]:
    """Move x to target_lufs, but keep the true peak at or below ceiling_dbtp.

    - Requested gain already safe: apply it ("gain").
    - Not safe, limiter=False: apply the largest gain that is safe ("capped"). It can be negative.
    - Not safe, limiter=True: apply the requested gain and limit() ("limited"). limit() works on
      samples, so measure the true peak afterwards and scale down by any excess.
    - No measurable loudness (-inf): return a copy with gain 0 ("unmeasurable").
    - Requested gain below 0.01 dB in size and safe: "none", return a copy.
    """
    raise NotImplementedError("HINT: decide with the true peak after the gain, before you touch the samples.")


def emilia_style(x: np.ndarray, target_dbfs: float = -20.0) -> np.ndarray:
    """The level step that Lesson 1.5 describes for Emilia-Pipe, on int16-range audio.

    1. gain = target_dbfs - rms_dbfs(x), clamped to [-3, +3] dB.
    2. Apply it and saturate to [-1, 1 - 2**-15]. (Rounding to integers is left out.)
    3. Divide by the largest magnitude.
    """
    raise NotImplementedError("HINT: follow the three steps in order.")
