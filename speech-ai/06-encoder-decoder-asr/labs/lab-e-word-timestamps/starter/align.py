"""token times from cross-attention, and from forced alignment (Lesson 6.4). You write this file.

Rows are tokens, columns are encoder positions of 20 ms. Read the order of steps for one
head as in Lesson 6.4: normalize, then median-filter. Then average the heads.
"""
from __future__ import annotations

import numpy as np

POSITIONS_PER_SECOND = 50


def normalize(weights: np.ndarray) -> np.ndarray:
    """At each position: subtract the mean over tokens and divide by the standard deviation over tokens.

    Population standard deviation. A position where all tokens are equal becomes 0.
    """
    raise NotImplementedError("HINT: Which axis asks: of all tokens, which one looks at this position?")


def median_filter(x: np.ndarray, width: int) -> np.ndarray:
    """Median over `width` neighbouring positions in each row. width is odd; 1 changes nothing.

    Extend both ends by reflection without repeating the edge value (numpy mode "reflect").
    """
    raise NotImplementedError("HINT: Smooth along time, never across tokens.")


def dtw_path(cost: np.ndarray) -> list[tuple[int, int]]:
    """Cheapest monotone path from (0, 0) to the last cell: moves diagonal, down, right.

    Every cell on the path adds its cost, the first one too. Ties: take the diagonal only
    when it is strictly cheapest, then down only when it is strictly cheapest, else right.
    On the first row only right is possible, and in the first column only down.
    """
    raise NotImplementedError("HINT: Fill the table, remember each move, then walk back from the last cell.")


def attention_starts(heads: list[np.ndarray], medfilt_width: int = 7) -> np.ndarray:
    """Start time in seconds of every row: the first position that the DTW path gives it."""
    raise NotImplementedError("HINT: Most attention must become the lowest cost.")


def forced_starts(log_probs: np.ndarray, tokens: list[int], blank: int = 0) -> np.ndarray:
    """CTC forced alignment. Start time in seconds of every token on the best path.

    log_probs is (frames, labels), one frame per 20 ms. States are blank, token 1, blank,
    token 2, ..., blank. A path starts in state 0 or 1 and ends in one of the last two
    states. It may stay, move by one state, or jump over a blank between two *different*
    tokens. The start of a token is the first frame in its state. ValueError when the
    audio has too few frames for any path.
    """
    raise NotImplementedError("HINT: Viterbi over 2n + 1 states. What must stand between two equal tokens?")
