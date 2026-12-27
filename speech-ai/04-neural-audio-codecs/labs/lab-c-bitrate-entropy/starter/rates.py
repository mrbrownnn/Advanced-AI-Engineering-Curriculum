"""Three rates that share the name "bitrate", and the level counts behind them. NumPy only."""
from __future__ import annotations

import numpy as np


def plugin_entropy(idx: np.ndarray) -> float:
    """Entropy in bits of the observed frequencies of a 1-D index array."""
    raise NotImplementedError("HINT: count, normalise, sum -p log2 p over the entries that occur.")


def uniform_reference(n: int, size: int, rng: np.random.Generator, repeats: int = 20) -> float:
    """Mean plugin_entropy of `repeats` samples of n indices drawn uniformly from `size` entries.

    This is what a perfectly used codebook would show with only n observations.
    """
    raise NotImplementedError("HINT: can 200 observations ever show 10 bits?")


def adaptive_code_bits(idx: np.ndarray, size: int, prior: float = 0.5) -> float:
    """Total bits an adaptive coder needs to send idx, in order.

    Before each index the coder uses only the past: P(k) = (count of k so far + prior) /
    (indices so far + size * prior). The cost of the index is -log2 P(k). The decoder can
    repeat the same counts, so no table has to be sent.
    """
    raise NotImplementedError("HINT: charge the index first, then add it to the counts.")


def rate_report(codes: np.ndarray, size: int, frame_rate: float) -> dict[str, float]:
    """Rates of one stream. codes [frames, levels]; each level has its own statistics.

    nominal_bps:  fixed-width indices
    entropy_bps:  plugin_entropy of each level, as if the decoder knew the frequencies
    adaptive_bps: adaptive_code_bits of each level
    tokens_per_s: indices per second
    """
    raise NotImplementedError("HINT: Lesson 4.4. Which of the four does a language model pay for?")


def saturation_level(distance: np.ndarray, tolerance: float) -> int:
    """distance[q-1] is the distortion with q levels. Return the smallest q such that every
    level count from q upward stays within `tolerance` of the distortion with all levels."""
    raise NotImplementedError("HINT: a curve need not fall at every step. Read the contract from the right.")


def levels_for_batch(batch: int, total: int, p: float, rng: np.random.Generator) -> np.ndarray:
    """DAC's quantizer dropout: levels used by each example of a batch, [batch] ints.

    The first int(batch * p) examples get a uniform draw from 1..total. The rest get total.
    """
    raise NotImplementedError("HINT: Lesson 4.4, steps 1-4. Is `total` itself a possible draw?")
