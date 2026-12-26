"""Leak and provenance checks for adaptation data (Lesson 19.4). Reference.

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


def _ngrams(text, n):
    return {tuple(text[i:i + n]) for i in range(max(1, len(text) - n + 1))}


def ngram_jaccard(a, b, n: int = 5) -> float:
    """|shared n-grams| / |all distinct n-grams|, on the sets of n-grams of a and b.

    A text shorter than n has one n-gram: the whole text. Two empty texts have similarity 1.
    """
    a, b = _ngrams(a, n), _ngrams(b, n)
    return len(a & b) / len(a | b)


def contaminated_eval_items(train_prompts, eval_prompts, *, n: int = 5, threshold: float = 0.8) -> list[int]:
    """Indices of evaluation prompts that have at least one near-duplicate (similarity >= threshold) in training."""
    return [i for i, e in enumerate(eval_prompts)
            if any(ngram_jaccard(t, e, n) >= threshold for t in train_prompts)]


def build_sft_set(mined, eval_prompts, *, eval_start_day: int, n: int = 5, threshold: float = 0.8):
    """Return (kept examples in their original order, manifest).

    An example is removed for the first reason that applies, in this order:
        "untrusted"       its source is not trusted
        "after_cutoff"    day >= eval_start_day
        "near_duplicate"  similarity >= threshold with any evaluation prompt
    manifest is {"mined", "kept", "untrusted", "after_cutoff", "near_duplicate": counts,
    "threshold", "ngram": settings, "sources": {source: kept count}}.
    """
    counts, kept, sources = {"untrusted": 0, "after_cutoff": 0, "near_duplicate": 0}, [], {}
    for ex in mined:
        if not ex.trusted:
            counts["untrusted"] += 1
        elif ex.day >= eval_start_day:
            counts["after_cutoff"] += 1
        elif any(ngram_jaccard(ex.prompt, e, n) >= threshold for e in eval_prompts):
            counts["near_duplicate"] += 1
        else:
            kept.append(ex)
            sources[ex.source] = sources.get(ex.source, 0) + 1
    return kept, {"mined": len(mined), "kept": len(kept), **counts, "threshold": threshold, "ngram": n, "sources": sources}
