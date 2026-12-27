"""What the sweep reports. You write this file. Images are RGB [N, 4, 4, 3] in [0, 1]."""
from __future__ import annotations


def saturation(rgb):
    """Mean HSV saturation of each image, shape [N]. S = (max - min) / max per pixel, 0 for black."""
    raise NotImplementedError("HINT: max and min over the color channels, then average over the pixels.")


def diversity(rgb) -> float:
    """Mean root-mean-square distance over all pairs of different images (one prompt, N seeds)."""
    raise NotImplementedError("HINT: do not count an image against itself.")


def value_at_alignment(align, value, target: float) -> float | None:
    """`value` where the curve first reaches alignment `target`, moving from low to high scale.

    align and value are lists in order of increasing guidance scale. Interpolate linearly between
    neighbours. Return value[0] if the first point already reaches the target, and None if no
    point does. The curve may fall again later; ignore that part.
    """
    raise NotImplementedError("HINT: comparing two methods at equal scale is not comparing them at equal alignment.")
