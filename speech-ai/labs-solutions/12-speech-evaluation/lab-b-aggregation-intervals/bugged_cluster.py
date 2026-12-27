"""Speaker bootstrap for the nightly report. Low memory: one replicate at a time.

Returns the replicates so that the report can plot them next to the interval.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Replicate:
    wer: float
    words: int                 # reference words in this resample
    speakers: tuple            # the speaker ids that were drawn, sorted


def speaker_bootstrap(errors, words, speaker, replicates: int = 1000, seed: int = 0) -> list[Replicate]:
    """Resample speakers with replacement and carry all their utterances."""
    errors, words, speaker = map(np.asarray, (errors, words, speaker))
    ids = np.unique(speaker)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(replicates):
        drawn = rng.choice(ids, size=len(ids), replace=True)
        rows = np.concatenate([np.flatnonzero(speaker == s) for s in drawn])
        total = int(words[rows].sum())
        out.append(Replicate(float(errors[rows].sum() / total), total, tuple(sorted(drawn.tolist()))))
    return out


def interval(reps: list[Replicate]) -> tuple[float, float]:
    """95% percentile interval."""
    low, high = np.percentile([r.wer for r in reps], [2.5, 97.5])
    return float(low), float(high)
