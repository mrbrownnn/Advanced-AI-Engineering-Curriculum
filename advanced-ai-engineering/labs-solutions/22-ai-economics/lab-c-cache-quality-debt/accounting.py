"""Cost and quality of a semantic cache, with hits and misses kept apart."""
from __future__ import annotations

import math


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = successes / n
    denom = 1 + z * z / n
    centre = p + z * z / (2 * n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - half) / denom, (centre + half) / denom


def semantic_model(hit: float, wrong: float, gen_success: float, lookup_cost: float,
                   gen_cost: float) -> tuple[float, float, float | None]:
    cost = lookup_cost + (1 - hit) * gen_cost
    success = gen_success * (1 - hit * wrong)
    return cost, success, cost / success if success > 0 else None


def run_cache(cache, queries) -> list[dict]:
    rows = []
    for q in queries:
        entry = cache.lookup(q.tenant, q.vector, q.at_s)
        if entry is None:
            cache.insert(q.tenant, q.vector, q.answer, q.at_s)
            rows.append({"at_s": q.at_s, "hit": False, "ok": q.model_correct,
                         "stale": False, "wrong_intent": False, "paired": q.paired})
            continue
        right_intent = entry.answer // 1000 == q.intent
        fresh = entry.answer == q.answer
        rows.append({"at_s": q.at_s, "hit": True, "ok": fresh and q.model_correct,
                     "stale": right_intent and not fresh, "wrong_intent": not right_intent,
                     "paired": q.paired})
    return rows


def summarize(rows: list[dict], lookup_cost: float, gen_cost: float) -> dict:
    n = len(rows)
    hits = [r for r in rows if r["hit"]]
    misses = [r for r in rows if not r["hit"]]
    ok = sum(r["ok"] for r in rows)

    def side(group):
        good = sum(r["ok"] for r in group)
        return {"n": len(group), "success": good / len(group) if group else None,
                "interval": wilson(good, len(group))}

    cost = lookup_cost * n + gen_cost * len(misses)
    return {
        "requests": n,
        "hit_share": len(hits) / n if n else 0.0,
        "hits": side(hits),
        "misses": side(misses),
        "success": ok / n if n else None,
        "success_interval": wilson(ok, n),
        "stale_hits": sum(r["stale"] for r in rows),
        "wrong_intent_hits": sum(r["wrong_intent"] for r in rows),
        "cost_per_request": cost / n if n else None,
        "cost_per_success": cost / ok if ok else None,
    }


def feasible(summary: dict, success_floor: float) -> bool:
    return summary["success_interval"][0] >= success_floor
