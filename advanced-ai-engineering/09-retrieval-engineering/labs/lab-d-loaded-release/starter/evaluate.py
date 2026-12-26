"""Offline evaluation with declared denominators and paired uncertainty (Lesson 9.6).

Fill the TODOs. Per-query metrics come from Lab A's ir_metrics.py.
"""
from __future__ import annotations

import numpy as np  # noqa: F401

from ir_metrics import ndcg_at_k, reciprocal_rank, unjudged_at_k  # noqa: F401


def evaluate_run(rankings: dict, grades: dict, k: int) -> dict:
    """{query id: {"ndcg", "rr", "unjudged"}} at cutoff k.

    rankings: query id -> ids, best first. grades: query id -> {id: grade}.
    ndcg and rr stay None for a query without relevant documents.
    ValueError if the two do not cover the same queries.
    """
    raise NotImplementedError("HINT: a query that silently disappears changes the denominator")


def summarize(per_query: dict) -> dict:
    """Keys: queries, scored, no_relevant, ndcg, mrr, unjudged.

    ndcg and mrr are means over the scored queries (None if there are none). unjudged is the
    total over ALL queries. queries = scored + no_relevant.
    """
    raise NotImplementedError("HINT: Lesson 9.6, zero-IDCG rule: exclude and report the count")


def paired_bootstrap(base: dict, cand: dict, n_boot: int = 2000, seed: int = 0, level: float = 0.95) -> dict:
    """Percentile interval for the mean of cand - base over queries.

    base, cand: query id -> value or None. Leave out queries where either side is None.
    Returns {"mean", "lo", "hi", "n"} (n = pairs used; all None and n = 0 if there are none).
    Same seed, same result. ValueError if the query ids differ.
    """
    raise NotImplementedError("HINT: what is the experimental unit, and what must stay together when you resample?")
