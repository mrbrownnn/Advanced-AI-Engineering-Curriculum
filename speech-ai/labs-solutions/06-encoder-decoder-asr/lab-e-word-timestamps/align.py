"""Reference: token times from cross-attention, and from forced alignment (Lesson 6.4). You write this file.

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
    centered = weights - weights.mean(0)
    std = weights.std(0)
    return np.divide(centered, std, out=np.zeros_like(centered), where=std > 1e-12)


def median_filter(x: np.ndarray, width: int) -> np.ndarray:
    """Median over `width` neighbouring positions in each row. width is odd; 1 changes nothing.

    Extend both ends by reflection without repeating the edge value (numpy mode "reflect").
    """
    if width % 2 == 0:
        raise ValueError("width must be odd")
    padded = np.pad(x, ((0, 0), (width // 2, width // 2)), mode="reflect")
    return np.median(np.lib.stride_tricks.sliding_window_view(padded, width, axis=1), axis=-1)


def dtw_path(cost: np.ndarray) -> list[tuple[int, int]]:
    """Cheapest monotone path from (0, 0) to the last cell: moves diagonal, down, right.

    Every cell on the path adds its cost, the first one too. Ties: take the diagonal only
    when it is strictly cheapest, then down only when it is strictly cheapest, else right.
    On the first row only right is possible, and in the first column only down.
    """
    n, m = cost.shape
    rows, inf = cost.tolist(), float("inf")
    previous, moves = [inf] * (m + 1), []
    previous[0] = 0.0
    for i in range(n):
        current, move = [inf], []
        for j in range(m):
            diagonal, down, right = previous[j], previous[j + 1], current[j]
            if diagonal < down and diagonal < right:
                best, k = diagonal, 0
            elif down < diagonal and down < right:
                best, k = down, 1
            else:
                best, k = right, 2
            current.append(rows[i][j] + best)
            move.append(k)
        previous = current
        moves.append(move)
    i, j, path = n - 1, m - 1, []
    while i >= 0 and j >= 0:
        path.append((i, j))
        k = moves[i][j]
        i, j = i - (k != 2), j - (k != 1)
    return path[::-1]


def attention_starts(heads: list[np.ndarray], medfilt_width: int = 7) -> np.ndarray:
    """Start time in seconds of every row: the first position that the DTW path gives it."""
    x = np.mean([median_filter(normalize(h), medfilt_width) for h in heads], axis=0)
    first: dict[int, int] = {}
    for i, j in dtw_path(-x):
        first.setdefault(i, j)
    return np.array([first[i] for i in range(len(x))]) / POSITIONS_PER_SECOND


def forced_starts(log_probs: np.ndarray, tokens: list[int], blank: int = 0) -> np.ndarray:
    """CTC forced alignment. Start time in seconds of every token on the best path.

    log_probs is (frames, labels), one frame per 20 ms. States are blank, token 1, blank,
    token 2, ..., blank. A path starts in state 0 or 1 and ends in one of the last two
    states. It may stay, move by one state, or jump over a blank between two *different*
    tokens. The start of a token is the first frame in its state. ValueError when the
    audio has too few frames for any path.
    """
    states = [blank] + [s for t in tokens for s in (t, blank)]
    n, e = len(states), log_probs[:, states]
    skip = np.array([k >= 2 and states[k] != blank and states[k] != states[k - 2] for k in range(n)])
    score = np.full(n, -np.inf)
    score[:2] = e[0, :2]
    back = np.zeros((len(e), n), dtype=int)
    for t in range(1, len(e)):
        options = np.stack([score, np.r_[-np.inf, score[:-1]],
                            np.where(skip, np.r_[-np.inf, -np.inf, score[:-2]], -np.inf)])
        back[t] = options.argmax(0)
        score = options.max(0) + e[t]
    k = n - 1 if n == 1 or score[n - 1] >= score[n - 2] else n - 2
    if not np.isfinite(score[k]):
        raise ValueError("too few frames for this token sequence")
    starts = np.zeros(len(tokens))
    for t in range(len(e) - 1, -1, -1):
        if k % 2:
            starts[k // 2] = t
        k -= back[t, k]
    return starts / POSITIONS_PER_SECOND
