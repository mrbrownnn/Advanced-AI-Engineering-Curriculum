"""Leak and provenance checks for adaptation data (Lesson 19.4). You write this file.

Text is a list of token ids. A higher Jaccard value means more similar.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Example:
    """Provided. One mined failure with its corrected response."""
    id: str
    prompt: tuple[int, ...]
    response: tuple[int, ...]
    source: str
    trusted: bool
    day: int


def ngram_jaccard(a, b, n: int = 5) -> float:
    """|shared n-grams| / |all distinct n-grams|, on the sets of n-grams of a and b.

    A text shorter than n has one n-gram: the whole text. Two empty texts have similarity 1.
    """
    raise NotImplementedError("HINT: intersection over union, not over the shorter text.")


def contaminated_eval_items(train_prompts, eval_prompts, *, n: int = 5, threshold: float = 0.8) -> list[int]:
    """Indices of evaluation prompts that have at least one near-duplicate (similarity >= threshold) in training."""
    raise NotImplementedError("HINT: Lesson 19.4 defines the rate over evaluation items, not over training items.")


def build_sft_set(mined, eval_prompts, *, eval_start_day: int, n: int = 5, threshold: float = 0.8):
    """Return (kept examples in their original order, manifest).

    An example is removed for the first reason that applies, in this order:
        "untrusted"       its source is not trusted
        "after_cutoff"    day >= eval_start_day
        "near_duplicate"  similarity >= threshold with any evaluation prompt
    manifest is {"mined", "kept", "untrusted", "after_cutoff", "near_duplicate": counts,
    "threshold", "ngram": settings, "sources": {source: kept count}}.
    """
    raise NotImplementedError("HINT: every mined example must be counted exactly once.")
