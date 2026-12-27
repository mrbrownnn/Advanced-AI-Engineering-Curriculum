"""Log, floors, scaling and PCEN (Lesson 2.4). You write this file.

energy  mel energies, shape [mel bins, frames], all >= 0
log_e   log energies of the same shape, before any relative floor
peak    the loudest log value that the relative floor is measured from
"""
from __future__ import annotations

import numpy as np

ABS_FLOOR = 1e-10      # on energy, before the log
DROP = 8.0             # the relative floor is peak - DROP, in log units


def log_energy(energy: np.ndarray, base: str = "log10") -> np.ndarray:
    """Log with the absolute floor. base is "log10" or "ln". No relative floor here."""
    raise NotImplementedError("HINT: silence must be finite. Clamp before or after the log?")


def scale(log_e: np.ndarray, peak: float | None = None) -> np.ndarray:
    """Relative floor and affine map of the Whisper contract. peak None: the maximum of log_e."""
    raise NotImplementedError("HINT: Lesson 2.4 gives the two steps. What does the peak map to when it is 0?")


def clamped_fraction(log_e: np.ndarray, peak: float | None = None) -> float:
    """Share of values that the relative floor raises (strictly below it)."""
    raise NotImplementedError("HINT: compare with the floor, not with the scaled output.")


def chunks(n_frames: int, chunk_frames: int) -> list[slice]:
    """Consecutive slices that cover 0..n_frames once. The last one may be shorter."""
    raise NotImplementedError("HINT: no frame may be dropped at the end.")


def scale_per_chunk(log_e: np.ndarray, chunk_frames: int) -> np.ndarray:
    """What a service does when it calls scale() on each chunk alone, joined again."""
    raise NotImplementedError("HINT: which peak does each chunk see?")


def smoothing(time_constant_s: float, sr: int, hop: int) -> float:
    """PCEN smoothing coefficient b for a time constant in seconds (librosa's formula)."""
    raise NotImplementedError("HINT: first convert the time constant to frames.")


def pcen(energy: np.ndarray, s: float = 0.025, alpha: float = 0.98, delta: float = 2.0, r: float = 0.5,
         eps: float = 1e-6) -> np.ndarray:
    """PCEN with the original paper's fixed constants.

    The smoother starts in steady state: M before the first frame equals energy[:, 0].
    Frame t uses M(t), which already includes frame t. Each mel bin is independent.
    """
    raise NotImplementedError("HINT: two equations. Update M first, then divide.")
