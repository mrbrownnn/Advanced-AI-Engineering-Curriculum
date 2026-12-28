"""Late interaction and its storage bill (Lessons 4.6 and 4.7). You write the TODOs.

A query or a page is an array (vectors, D) of unit vectors. An index may also hold all-zero vectors:
padding that a batched encoder left behind.
"""
from __future__ import annotations

import numpy as np


def maxsim(q, d) -> float:
    """Raw late-interaction score of one query against one page. Not symmetric."""
    raise NotImplementedError("HINT: Lesson 4.6: which axis gets the max, and which one the sum?")


def score_matrix(queries, pages) -> np.ndarray:
    """(Q, P) raw scores for lists of arrays with different lengths.

    The score of a page must not depend on the other pages in the list. If you pad, padding must never win a max.
    """
    raise NotImplementedError("HINT: a zero vector beats every negative similarity. A plain double loop is a correct start.")


def length_normalized(raw, queries) -> np.ndarray:
    """(Q, P) raw scores divided by the number of NON-ZERO vectors of each query."""
    raise NotImplementedError("HINT: Lesson 4.6: the training loss divides, the scoring function does not.")


def strip_padding(vectors) -> np.ndarray:
    """The page without its all-zero vectors. Order is kept."""
    raise NotImplementedError("HINT: look at whole rows. A real vector may contain some zeros.")


def pool_vectors(vectors, factor: int) -> np.ndarray:
    """Hierarchical token pooling as in colpali-engine: at most max(len // factor, 1) unit vectors.

    Build the matrix 1 - cosine between all vectors. Give its ROWS as observations to Ward linkage with Euclidean
    distance (scipy.cluster.hierarchy.linkage), cut the tree with fcluster(..., criterion="maxclust"), average the original
    vectors of each cluster, normalize. Output order: by cluster label. factor 1 returns the input unchanged.
    Raises ValueError if any vector is all zero: strip the padding first.
    """
    raise NotImplementedError("HINT: Lesson 4.7. Do not pass 1 - cosine as a distance matrix; that is another algorithm.")


def page_bytes(n_vectors: int, dim: int, bits: int = 16) -> float:
    """Bytes for one page, without ids or metadata. bits = 16 for fp16, 8 for int8, 1 for binary codes."""
    raise NotImplementedError("HINT: vectors x dimension x bytes per value.")


def index_gib(bytes_per_page: float, pages: float) -> float:
    """Index size in GiB (2**30 bytes), not in decimal GB."""
    raise NotImplementedError("HINT: planning in decimal GB is about 7% off.")


def ndcg_at_5(scores, target) -> np.ndarray:
    """(Q,) nDCG@5 when exactly one page, target[q], is relevant with gain 1. A tied page with a lower index ranks first."""
    raise NotImplementedError("HINT: the ideal DCG is 1. Rank 0 gives 1, rank 1 gives 1 / log2(3), rank 5 gives 0.")
