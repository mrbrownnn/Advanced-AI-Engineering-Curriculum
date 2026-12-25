"""Padding accounting for one padded dimension at a time (Lesson 21.3)."""
from __future__ import annotations


def padded_slots(lengths: list[int]) -> int:
    """Slots a dense batch allocates: len(batch) x longest item. 0 for an empty batch."""
    raise NotImplementedError("HINT: Every item is padded to the longest one.")


def padding_efficiency(lengths: list[int]) -> float:
    """Useful over allocated slots, in (0, 1]. An empty or all-zero batch wastes nothing: 1.0."""
    raise NotImplementedError("HINT: Lesson 21.3 formula: useful over allocated.")


def pooled_efficiency(batches: list[list[int]]) -> float:
    """Efficiency over many batches: total useful / total allocated (not a mean of ratios)."""
    raise NotImplementedError("HINT: Add the slots first, then divide.")
