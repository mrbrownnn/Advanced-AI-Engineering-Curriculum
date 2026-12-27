"""Provided. A simulated population of speakers and utterances for two ASR systems.

rate(utterance) = base * speaker effect * utterance effect, capped at 0.95. Both effects are
log-normal with mean 1, and both systems share them: a hard speaker is hard for both. Errors
are binomial in the reference length. System B has rate * ratio, and with probability
`p_hallucinate` it adds HALLUCINATED words to an utterance.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

HALLUCINATED = 12


@dataclass(frozen=True)
class Population:
    base: float = 0.08
    speaker_sd: float = 0.6            # 0: speakers do not differ
    utterance_sd: float = 0.5
    ratio: float = 0.9                 # rate of B / rate of A
    p_hallucinate: float = 0.0


@dataclass(frozen=True)
class TestSet:
    speaker: np.ndarray                # one entry per utterance in all four arrays
    words: np.ndarray                  # reference length, >= 1
    errors_a: np.ndarray
    errors_b: np.ndarray


def _rates(pop, speaker, rng):
    def effect(sd, n):
        return np.exp(sd * rng.standard_normal(n) - sd * sd / 2)
    return np.minimum(0.95, pop.base * effect(pop.speaker_sd, speaker.max() + 1)[speaker]
                      * effect(pop.utterance_sd, len(speaker)))


def sample(pop: Population, speakers: int, per_speaker: int, seed) -> TestSet:
    """Speaker s contributes 1 to 2 * per_speaker - 1 utterances of 2 to 24 words."""
    rng = np.random.default_rng(seed)
    speaker = np.repeat(np.arange(speakers), rng.integers(1, 2 * per_speaker, speakers))
    words = rng.integers(2, 25, len(speaker))
    rate = _rates(pop, speaker, rng)
    b = rng.binomial(words, rate * pop.ratio) + HALLUCINATED * (rng.random(len(words)) < pop.p_hallucinate)
    return TestSet(speaker, words, rng.binomial(words, rate), b)


def true_wer_a(pop: Population) -> float:
    """Pooled WER of system A over the whole population (2 million speakers, one utterance each)."""
    return float(_rates(pop, np.arange(2_000_000), np.random.default_rng(123)).mean())
