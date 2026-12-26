"""Cost and quality of a semantic cache, with hits and misses kept apart.

Costs here are USD floats used only for ratios; the ledger of LAB A is where
billed money lives. All values are SYNTHETIC.
"""
from __future__ import annotations


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion. n == 0 gives (0.0, 1.0)."""
    raise NotImplementedError("HINT: not the normal p +/- z*se interval; it must stay inside [0, 1]")


def semantic_model(hit: float, wrong: float, gen_success: float, lookup_cost: float,
                   gen_cost: float) -> tuple[float, float, float | None]:
    """Lesson 22.4 model: (cost per request, success probability, cost per success).

    wrong: probability a hit returns a wrong or stale answer. None if success is 0.
    """
    raise NotImplementedError("HINT: which cost is paid on every request?")


def run_cache(cache, queries) -> list[dict]:
    """Drive the cache in order. On a miss, insert the fresh answer (q.answer).

    One row per query with keys: at_s, hit, ok, stale, wrong_intent, paired.
    An answer id is intent*1000 + version.
    - miss: ok = q.model_correct.
    - hit: ok only if the cached answer is the current answer of this intent AND
      q.model_correct (the same baseline difficulty applies to the reused answer).
      stale = right intent, old version. wrong_intent = another intent's answer.
    """
    raise NotImplementedError("HINT: correctness is judged against now, not against what was cached")


def summarize(rows: list[dict], lookup_cost: float, gen_cost: float) -> dict:
    """Keys: requests, hit_share, hits, misses, success, success_interval,
    stale_hits, wrong_intent_hits, cost_per_request, cost_per_success.

    hits and misses are dicts {n, success, interval}; success is None when n == 0.
    cost_per_success is None with zero successes.
    """
    raise NotImplementedError("HINT: one overall success rate hides what hits do")


def feasible(summary: dict, success_floor: float) -> bool:
    """True if the LOWER bound of the success interval reaches the floor."""
    raise NotImplementedError("HINT: a point estimate is not a gate")
