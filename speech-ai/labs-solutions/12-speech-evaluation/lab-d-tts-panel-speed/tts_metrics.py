"""SIM and ASR-WER with named instruments (Lesson 12.6). You write the bodies.

Uses align() and tokens() from your Lab A harness.py.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

from harness import align, tokens
from transcribers import DIGITS


def cosine(a, b) -> float:
    """Cosine similarity in [-1, 1]. Raises ValueError if either vector is zero."""
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        raise ValueError("a zero embedding has no direction")
    return float(np.dot(a, b) / (na * nb))


def sim_scores(embed, prompts, outputs) -> np.ndarray:
    """One cosine per (prompt, output) pair. `embed` maps audio to a vector; the same embedder
    is used on both sides."""
    return np.array([cosine(embed(p), embed(o)) for p, o in zip(prompts, outputs, strict=True)])


def seed_cleanup(text: str) -> str:
    """Lowercase, delete every punctuation character except the apostrophe, single spaces.
    Digits stay digits."""
    return " ".join("".join(c for c in text.lower() if c.isalnum() or c.isspace() or c == "'").split())


def number_cleanup(text: str) -> str:
    """seed_cleanup, then every number word of DIGITS becomes its digits."""
    return " ".join(DIGITS.get(w, w) for w in seed_cleanup(text).split())


def asr_errors(texts, transcripts, cleanup) -> tuple[np.ndarray, np.ndarray]:
    """(errors, reference words) per utterance. The input text is the reference; `cleanup` is
    applied to both sides."""
    c = [align(tokens(cleanup(r)), tokens(cleanup(h))) for r, h in zip(texts, transcripts, strict=True)]
    return np.array([x.errors for x in c]), np.array([x.ref_len for x in c])


def paired_difference(p, q) -> tuple[float, float, float]:
    """(mean, low, high) of q - p over paired items: a 95% Student-t interval on the differences."""
    d = np.asarray(q, float) - np.asarray(p, float)
    half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return float(d.mean()), float(d.mean() - half), float(d.mean() + half)


def verdict(interval, higher_is_better: bool) -> str:
    """"P" or "Q" when the interval of q - p excludes 0, else "tie"."""
    _, lo, hi = interval
    if lo <= 0 <= hi:
        return "tie"
    return "Q" if (lo > 0) == higher_is_better else "P"


def changed_swaps(verdicts: dict) -> list[tuple]:
    """Instrument swaps that reverse a ranking.

    Keys are tuples of instrument names, for example ("weak", "seed"). A swap changes exactly ONE
    element of the key. Return the sorted pairs (key1, key2), key1 < key2, where one verdict is "P"
    and the other is "Q". A tie is not a reversal.
    """
    keys = sorted(verdicts)
    return [(a, b) for i, a in enumerate(keys) for b in keys[i + 1:]
            if sum(x != y for x, y in zip(a, b)) == 1 and {verdicts[a], verdicts[b]} == {"P", "Q"}]
