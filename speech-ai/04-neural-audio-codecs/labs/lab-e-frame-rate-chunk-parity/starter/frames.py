"""Frame arithmetic, chunked encoding, and mismatch by distance to a chunk boundary."""
from __future__ import annotations

from typing import Callable

import numpy as np


def crop_frames(seconds: float, rate: float) -> int:
    """Whole token frames in a training crop. The product must not suffer from binary
    rounding: crop_frames(0.29, 100) is 29."""
    raise NotImplementedError("HINT: Lesson 4.7, K_clip. Fraction(str(x)) keeps a decimal exact.")


def matched_crop(frames: int, rate: float) -> float:
    """Crop length in seconds that holds `frames` token frames."""
    raise NotImplementedError("HINT: invert the relation above.")


def frame_index(seconds: float, sample_rate: int, hop: int) -> int:
    """Index of the token frame that contains the sample at `seconds`.
    Take the sample index first: round(seconds * sample_rate)."""
    raise NotImplementedError("HINT: align by sample offset. Where would a rounded frame rate enter?")


def step_counts(rate: float, levels: int, seconds: float) -> dict[str, float]:
    """{"flat": steps if every index is one step, "frame": steps if a frame is one step}."""
    raise NotImplementedError("HINT: Lesson 4.7, S_flat and S_frame, without delay offsets.")


def chunked_encode(encode: Callable[[np.ndarray], np.ndarray], wave: np.ndarray, window: int, hop: int) -> np.ndarray:
    """Encode consecutive windows independently and concatenate the codes [frames, levels].

    window: requested samples per chunk. Round it up to a multiple of hop, so that every
    chunk but the last ends on a frame edge.
    """
    raise NotImplementedError("HINT: what happens to the frame grid if a window ends inside a frame?")


def boundary_distance(n_frames: int, window_frames: int) -> np.ndarray:
    """For each frame, the number of whole frames between it and the nearest chunk boundary.

    Boundaries lie before frames window_frames, 2 * window_frames, ... inside the file. The
    start and the end of the file are not boundaries. Both frames that touch a boundary have
    distance 0. With no boundary inside the file, every distance is n_frames.
    """
    raise NotImplementedError("HINT: a frame before boundary b is b - 1 - i away. What about a frame after it?")


def mismatch_by_distance(whole: np.ndarray, chunked: np.ndarray, distance: np.ndarray, last: int) -> np.ndarray:
    """Share of differing codes, [last + 1, levels]. Row d covers frames at distance d. The final
    row covers all frames at distance >= last. A row without frames is NaN."""
    raise NotImplementedError("HINT: one global percentage hides where the mismatches are.")
