"""Frame arithmetic for a stack of unpadded 1-D convolutions (Lesson 3.2). You write this file.

Units: n, r and j are samples; frame indices start at 0; `sr` is samples per second.
Use integer arithmetic for counts and positions. Convert to milliseconds only at the end.
"""
from __future__ import annotations


def frame_trace(n: int, kernels, strides) -> list[int]:
    """Lengths [n, after layer 1, ..., after the last layer].

    A layer whose input is shorter than its kernel gives 0, and every later layer gives 0 too.
    Counts are never negative. Raise ValueError if the two lists differ in length.
    """
    if len(kernels) != len(strides):
        raise ValueError("kernels and strides must have the same length")
    out = [n]
    for k, s in zip(kernels, strides):
        n = (n - k) // s + 1 if n >= k else 0
        out.append(n)
    return out


def frame_count(n: int, kernels, strides) -> int:
    """Number of output frames for n input samples."""
    return frame_trace(n, kernels, strides)[-1]


def receptive_field(kernels, strides) -> tuple[int, int]:
    """(r, j): samples seen by one output frame, and samples between adjacent output frames."""
    r, j = 1, 1
    for k, s in zip(kernels, strides):
        r += (k - 1) * j
        j *= s
    return r, j


def closed_form(n: int, r: int, j: int) -> int:
    """Frame count from the receptive field and the jump alone. 0 when no frame fits."""
    return (n - r) // j + 1 if n >= r else 0


def frame_span(i: int, r: int, j: int) -> tuple[int, int]:
    """Half-open sample range [start, end) that frame i sees."""
    return i * j, i * j + r


def centre_ms(i: int, r: int, j: int, sr: int = 16000) -> float:
    """Time of the centre of frame i, in ms: the midpoint of its sample range."""
    start, end = frame_span(i, r, j)
    return 1000 * (start + end) / 2 / sr


def rate_drift_ms(i: int, j: int, assumed_fps: float, sr: int = 16000) -> float:
    """Error in ms when the start of frame i is computed as i / assumed_fps.

    Positive means that the computed time is late. This isolates the rate error: the
    offset between the start and the centre of a frame is not part of it.
    """
    return 1000 * (i / assumed_fps - i * j / sr)


def audit(kernels, claimed_kernels, strides, lengths, sr: int = 16000) -> dict:
    """Compare the kernels a model really has with the kernels some document claims.

    Return a dict with
      actual, claimed      (r, j) for each kernel list
      lengths, mismatches  how many lengths were tested, and how many get a different count
      first_mismatch       smallest tested length that differs, or None
      whole_second         (tested, mismatches) for lengths that are multiples of sr
      other                (tested, mismatches) for all other lengths
    """
    lengths = list(lengths)
    bad = [n for n in lengths if frame_count(n, kernels, strides) != frame_count(n, claimed_kernels, strides)]
    whole, bad_whole = sum(n % sr == 0 for n in lengths), sum(n % sr == 0 for n in bad)
    return {"actual": receptive_field(kernels, strides), "claimed": receptive_field(claimed_kernels, strides),
            "lengths": len(lengths), "mismatches": len(bad), "first_mismatch": min(bad, default=None),
            "whole_second": (whole, bad_whole), "other": (len(lengths) - whole, len(bad) - bad_whole)}
