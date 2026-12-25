"""Late interaction, bounded reranking, cost, frontier (Lesson 9.5). Fill the TODOs."""
from __future__ import annotations

import numpy as np


def maxsim(Q: np.ndarray, D: np.ndarray) -> float:
    """MaxSim of unit token vectors Q (query tokens, dim) and D (document tokens, dim).

    0.0 when either side has no tokens.
    """
    raise NotImplementedError("HINT: which axis takes the max, which one the sum?")


def pooled_cosine(Q: np.ndarray, D: np.ndarray) -> float:
    """Cosine of the two mean-pooled vectors. 0.0 when a side has no tokens or no direction."""
    raise NotImplementedError("HINT: average first, compare once")


def rerank(candidates, score_fn, depth: int) -> list:
    """Reorder the first `depth` candidates by score_fn(id), highest first.

    Equal scores keep the incoming order. Candidates below depth keep their order and stay
    behind all reranked ones. Call score_fn once per reranked candidate and never for others.
    """
    raise NotImplementedError("HINT: a reranker reorders its pool; it never adds to it")


def rerank_cost(lengths, batch_size: int, max_len: int) -> dict:
    """Token work for scoring one query's candidates, in the given order.

    lengths: tokens per candidate. Each candidate is cut to max_len. Batches are consecutive
    groups of batch_size, and every row in a batch is padded to that batch's longest row.
    Keys: batches, padded_tokens (what the hardware processes), real_tokens (after the cut),
    peak_batch_tokens (largest padded batch), truncated (candidates longer than max_len).
    All zero for no candidates.
    """
    raise NotImplementedError("HINT: a batch costs rows * longest row")


def pareto(points: list[dict], cost: str, quality: str) -> list[dict]:
    """Points that no other point dominates, cheapest first.

    q dominates p if q costs no more, is at least as good, and is strictly better on one of
    the two. Of several identical points keep one.
    """
    raise NotImplementedError("HINT: walk from cheap to expensive; when does a point earn its cost?")
