"""Exact dense search (Lesson 9.2). Fill the TODOs. Labs C, D and E import this module."""
from __future__ import annotations

import numpy as np


def normalize(X: np.ndarray) -> np.ndarray:
    """Scale each vector (last axis) to unit L2 norm. A zero vector stays zero (no NaN)."""
    raise NotImplementedError("HINT: what is 0 / 0 here, and who passes a zero vector?")


def similarity(q: np.ndarray, D: np.ndarray, metric: str) -> np.ndarray:
    """Score q (dim,) against every row of D (n, dim). Larger is always better.

    metric: "ip" (inner product), "cosine", or "l2" (NEGATIVE Euclidean distance).
    Use the vectors as given: only "cosine" may normalize. Other names raise ValueError.
    """
    raise NotImplementedError("HINT: three metrics, three different uses of |d| (Lesson 9.2, step 4)")


def exact_search(q, D, ids, k: int, metric: str = "cosine") -> list[tuple[str, float]]:
    """Score every row of D. Return the best k (id, score), ties by ascending id.

    An all-zero query means the encoder knew none of its words. Return [] so the
    failure is visible instead of returning k arbitrary documents.
    """
    raise NotImplementedError("HINT: this is the ground truth for ANN recall in Lab B; no shortcuts")
