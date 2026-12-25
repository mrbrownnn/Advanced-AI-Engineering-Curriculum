"""Padding accounting for one padded dimension at a time (Lesson 21.3)."""
from __future__ import annotations


def padded_slots(lengths: list[int]) -> int:
    """Slots a dense batch allocates: len(batch) x longest item. 0 for an empty batch."""
    return len(lengths) * max(lengths) if lengths else 0


def padding_efficiency(lengths: list[int]) -> float:
    """Useful over allocated slots, in (0, 1]. An empty or all-zero batch wastes nothing: 1.0."""
    slots = padded_slots(lengths)
    return sum(lengths) / slots if slots else 1.0


def pooled_efficiency(batches: list[list[int]]) -> float:
    """Efficiency over many batches: total useful / total allocated (not a mean of ratios)."""
    slots = sum(padded_slots(b) for b in batches)
    return sum(sum(b) for b in batches) / slots if slots else 1.0
