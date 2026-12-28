"""Retrieval ranks and metrics with a stated tie rule (Lesson 4.3). You write the TODOs.

`scores[q, j]` is the score of candidate j for query q. Higher is better. All ranks count from 0.
Tie rule (open_clip): a tied candidate with a LOWER index is ranked above the positive.
"""
from __future__ import annotations

import numpy as np


def paired_ranks(scores) -> np.ndarray:
    """Rank of candidate q for query q, for a square score matrix. ValueError if it is not square."""
    raise NotImplementedError("HINT: Lesson 4.3 writes the rank as two counts. The second one is about ties.")


def multi_positive_ranks(scores, positive) -> np.ndarray:
    """Best rank over the positives of each query. `positive` is a boolean array shaped like `scores`.

    The rank of one positive ignores the other positives of the same query. ValueError if a query has none.
    """
    raise NotImplementedError("HINT: only negatives can push a positive down. Take the minimum last.")


def summarize(ranks) -> dict:
    """{"R@1", "R@5", "R@10", "median_rank", "mean_rank"}.

    R@K is the share of ranks below K. Median rank is floor(median) + 1, mean rank is mean + 1.
    """
    raise NotImplementedError("HINT: check yourself on ranks [0, 3, 12, 1, 0] from the lesson.")


def tied_queries(scores, positive) -> int:
    """Number of queries for which at least one NEGATIVE has exactly the score of the best positive."""
    raise NotImplementedError("HINT: a tie between two positives does no harm. Do not count it.")


def cosine_report(image_features, text_features, seed: int = 0) -> dict:
    """What cosines this checkpoint produces. Row i of both RAW feature arrays belongs together.

    matched   [5th percentile, median, 95th percentile] of cos(image i, text i)
    random    the same for cos(image i, text j), with j drawn at random and never equal to i
    centre_distance   Euclidean distance between the mean unit image vector and the mean unit text vector
    """
    raise NotImplementedError("HINT: normalize each row first. A random shift of 1 to n-1 gives a j that is never i.")


def threshold_quality(scores, positive, threshold: float) -> dict:
    """{"precision", "recall"} of the rule "return every pair with score >= threshold", over all pairs.

    Precision is NaN when nothing is returned.
    """
    raise NotImplementedError("HINT: pool all query-candidate pairs. The number of negatives matters here.")
