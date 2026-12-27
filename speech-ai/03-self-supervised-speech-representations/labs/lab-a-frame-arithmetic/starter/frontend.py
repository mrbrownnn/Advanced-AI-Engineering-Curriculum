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
    raise NotImplementedError("HINT: how many positions does one kernel fit in? Then feed the answer to the next layer.")


def frame_count(n: int, kernels, strides) -> int:
    """Number of output frames for n input samples."""
    raise NotImplementedError("HINT: you already have the whole trace.")


def receptive_field(kernels, strides) -> tuple[int, int]:
    """(r, j): samples seen by one output frame, and samples between adjacent output frames."""
    raise NotImplementedError("HINT: a kernel step in layer i is as wide as the jump *before* layer i.")


def closed_form(n: int, r: int, j: int) -> int:
    """Frame count from the receptive field and the jump alone. 0 when no frame fits."""
    raise NotImplementedError("HINT: treat the whole stack as one convolution.")


def frame_span(i: int, r: int, j: int) -> tuple[int, int]:
    """Half-open sample range [start, end) that frame i sees."""
    raise NotImplementedError("HINT: where does frame 0 start, and how far does each frame move?")


def centre_ms(i: int, r: int, j: int, sr: int = 16000) -> float:
    """Time of the centre of frame i, in ms: the midpoint of its sample range."""
    raise NotImplementedError("HINT: a frame does not sit at its left edge.")


def rate_drift_ms(i: int, j: int, assumed_fps: float, sr: int = 16000) -> float:
    """Error in ms when the start of frame i is computed as i / assumed_fps.

    Positive means that the computed time is late. This isolates the rate error: the
    offset between the start and the centre of a frame is not part of it.
    """
    raise NotImplementedError("HINT: subtract the true start time of the same frame.")


def audit(kernels, claimed_kernels, strides, lengths, sr: int = 16000) -> dict:
    """Compare the kernels a model really has with the kernels some document claims.

    Return a dict with
      actual, claimed      (r, j) for each kernel list
      lengths, mismatches  how many lengths were tested, and how many get a different count
      first_mismatch       smallest tested length that differs, or None
      whole_second         (tested, mismatches) for lengths that are multiples of sr
      other                (tested, mismatches) for all other lengths
    """
    raise NotImplementedError("HINT: count every length, then split the same counts into two groups.")
