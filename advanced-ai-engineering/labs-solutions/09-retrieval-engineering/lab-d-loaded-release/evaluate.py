"""Reference: offline evaluation with declared denominators and paired uncertainty."""
from __future__ import annotations

import numpy as np

from ir_metrics import ndcg_at_k, reciprocal_rank, unjudged_at_k


def evaluate_run(rankings: dict, grades: dict, k: int) -> dict:
    if set(rankings) != set(grades):
        raise ValueError("rankings and grades must cover the same queries")
    return {q: {"ndcg": ndcg_at_k(rankings[q], grades[q], k), "rr": reciprocal_rank(rankings[q], grades[q], k),
                "unjudged": unjudged_at_k(rankings[q], grades[q], k)} for q in grades}


def summarize(per_query: dict) -> dict:
    scored = [r for r in per_query.values() if r["ndcg"] is not None]
    return {"queries": len(per_query), "scored": len(scored), "no_relevant": len(per_query) - len(scored),
            "ndcg": float(np.mean([r["ndcg"] for r in scored])) if scored else None,
            "mrr": float(np.mean([r["rr"] for r in scored])) if scored else None,
            "unjudged": sum(r["unjudged"] for r in per_query.values())}


def paired_bootstrap(base: dict, cand: dict, n_boot: int = 2000, seed: int = 0, level: float = 0.95) -> dict:
    if set(base) != set(cand):
        raise ValueError("both systems must be scored on the same queries")
    d = np.array([cand[q] - base[q] for q in sorted(base) if base[q] is not None and cand[q] is not None])
    if len(d) == 0:
        return {"mean": None, "lo": None, "hi": None, "n": 0}
    rng = np.random.default_rng(seed)
    means = d[rng.integers(len(d), size=(n_boot, len(d)))].mean(axis=1)
    tail = (1 - level) / 2
    return {"mean": float(d.mean()), "lo": float(np.quantile(means, tail)),
            "hi": float(np.quantile(means, 1 - tail)), "n": len(d)}
