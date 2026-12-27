"""PROVIDED: synthetic sentences and the hand-set parts of a toy attention decoder.

Nothing here is trained. The weights are one hand-picked setting for which 3 s plain sentences work.
Other settings that pass the same check fail more, or less, on longer inputs. No failure is
programmed in for a given input; failures come out of the attention loop that you write.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FRAME_RATE = 22050 / 256       # mel frames per second
MEAN_FRAMES = 7.18             # frames per symbol, Lesson 8.1
SYMBOLS, DIM = 40, 32
_EMB = np.random.default_rng(5).normal(size=(SYMBOLS, DIM))
_EMB /= np.linalg.norm(_EMB, axis=1, keepdims=True)


@dataclass(frozen=True)
class Sentence:
    symbols: np.ndarray        # (L,) symbol ids
    durations: np.ndarray      # (L,) frames that natural speech would need
    kind: str                  # "plain" or "repetitive"

    @property
    def seconds(self) -> float:
        return float(self.durations.sum() / FRAME_RATE)


@dataclass(frozen=True)
class Config:
    content_weight: float = 6.0
    location_weight: float = 12.0
    dropout: float = 0.5          # on the query, also at inference, like the pinned prenet
    gate_threshold: float = 0.5
    max_decoder_steps: int = 1000


def make_sentence(seconds: float, kind: str, seed: int) -> Sentence:
    """A random symbol string of about this many seconds. "repetitive": the middle repeats one word."""
    rng = np.random.default_rng((seed, int(seconds * 10)))
    n = max(6, round(seconds * FRAME_RATE / MEAN_FRAMES))
    symbols = rng.integers(0, SYMBOLS, n)
    if kind == "repetitive":
        word = rng.choice(SYMBOLS, 4, replace=False)
        copies = max(2, n // 12)
        at = (n - 4 * copies) // 2
        symbols[max(at, 0):max(at, 0) + 4 * copies] = np.tile(word, copies)[:n - max(at, 0)]
    durations = np.clip(np.round(rng.lognormal(np.log(6.5), 0.45, n)), 2, 25)
    return Sentence(symbols, durations, kind)


def encode(symbols: np.ndarray) -> np.ndarray:
    """Encoder states (L, DIM): the symbol plus a little of each neighbour. Position is not encoded."""
    e = _EMB[symbols]
    h = e.copy()
    h[1:] += 0.3 * e[:-1]
    h[:-1] += 0.3 * e[1:]
    return h / np.linalg.norm(h, axis=1, keepdims=True)


def location_score(cumulative: np.ndarray, durations: np.ndarray) -> np.ndarray:
    """(L,) in [-1, 1]: high where the previous symbol is used up and this one is not.

    Stands for the learned location layer. `cumulative` is the sum of all past attention weights.
    """
    used = np.minimum(cumulative / durations, 1.0) ** 6
    before = np.concatenate([[1.0], used[:-1]])
    return before - used


def gate_logit(cumulative: np.ndarray, durations: np.ndarray, rng) -> float:
    """Grows as the last symbol is used up. Noisy, and it saturates near 2."""
    return float(10 * (min(cumulative[-1] / durations[-1], 1.0) - 0.8) + rng.normal(0, 0.5))


def dropout(x: np.ndarray, p: float, rng) -> np.ndarray:
    return x * (rng.random(x.shape) >= p) / (1 - p) if p else x


def symbol_error_rate(want, got) -> float:
    """Edit distance over reference length: a stand-in for round-trip word error rate."""
    row = np.arange(len(got) + 1)
    got = np.asarray(got)
    for i, w in enumerate(want, 1):
        best = np.minimum(row[1:] + 1, row[:-1] + (got != w)) if len(got) else row[1:]
        new = np.concatenate([[i], best])
        new = np.minimum.accumulate(new - np.arange(len(new))) + np.arange(len(new))
        row = new
    return float(row[-1] / max(len(want), 1))
