"""Provided simulator for Lab D: questions, four routes plus a control, and a queue.

This is a SIMULATION. No model is called and no number below describes a real product.
What each route is good at follows partly from these ASSUMPTIONS, so vary them:
- RAG reads ~3,000 tokens and finds each needed passage with a per-slice hit rate.
- Long context (LC) reads the whole eligible corpus, so it never misses a passage.
- The reader uses present evidence with P = base * exp(-irrelevant_tokens / dilution_tokens).
- A cached prefix makes LC tokens cheap and fast, but is rebuilt only every
  prefix_refresh_s, so it can miss a recent update.
- All routes share one source snapshot, one eligible set and one reader.
Each question has fixed random draws, so routes are compared on paired outcomes.
"""
from __future__ import annotations

import heapq
import math
import random
from dataclasses import dataclass

SLICES = ("lookup", "multi_evidence", "temporal", "long_noisy", "no_context_needed", "no_answer")
HIT_RATE = {"lookup": 0.93, "multi_evidence": 0.85, "temporal": 0.93, "long_noisy": 0.75}
NEEDED = {"lookup": 1, "multi_evidence": 3, "temporal": 1, "long_noisy": 1}
ROUTES = ("rag", "long_context", "hybrid", "lc_cached")      # "closed_book" is a control


@dataclass(frozen=True)
class Assumptions:
    base: float = 0.95
    abstain_base: float = 0.90        # P(correct abstention) on no_answer before dilution
    dilution_tokens: float = 400_000
    rag_tokens: int = 3_000
    index_lag_s: float = 20.0         # RAG and fresh LC see updates after this lag
    prefix_refresh_s: float = 600.0
    read_tok_per_s: float = 40_000
    cached_speedup: float = 10.0
    generate_s: float = 0.8
    search_s: float = 0.1
    router_s: float = 0.1
    usd_per_token: float = 5e-7
    cached_price: float = 0.1         # cached tokens cost this share of the normal price
    prefix_rebuild_share: float = 0.05  # share of one full prefix write charged per request
    usd_output: float = 0.002
    usd_search: float = 0.0005
    usd_router: float = 0.0002
    servers: int = 12
    timeout_s: float = 20.0


@dataclass(frozen=True)
class Question:
    qid: int
    slice: str
    corpus_tokens: int       # size of the whole eligible corpus for this question
    retrieved_all: bool      # would RAG find every needed passage?
    signal: float            # retrieval confidence in [0, 1] that a router may look at
    update_age_s: float      # how long before the request the needed fact last changed
    u: float                 # shared random draw that decides correctness


@dataclass(frozen=True)
class Record:
    qid: int
    slice: str
    route_used: str
    correct: bool            # correct with complete support, or a correct abstention
    stale: bool              # answered from a version older than the pinned snapshot
    unauthorized: int        # passages used that the user may not read
    latency_s: float         # queueing included; equals the timeout if timed_out
    cost_usd: float
    timed_out: bool


def make_questions(per_slice: int = 100, seed: int = 31, signal_shift: float = 0.0) -> list[Question]:
    """signal_shift moves the router's input without changing any answer (router drift)."""
    rng, out = random.Random(seed), []
    kinds = [s for s in SLICES for _ in range(per_slice)]
    rng.shuffle(kinds)
    for i, s in enumerate(kinds):
        hit = all([rng.random() < HIT_RATE[s] for _ in range(NEEDED[s])]) if s in NEEDED else True
        centre = {"no_answer": 0.30, "no_context_needed": 0.40}.get(s, 0.75 if hit else 0.45)
        signal = min(1.0, max(0.0, rng.gauss(centre + signal_shift, 0.15)))
        tokens = rng.randint(90_000, 150_000) if s == "long_noisy" else rng.randint(15_000, 60_000)
        age = rng.expovariate(1 / 1800) if s == "temporal" else math.inf
        out.append(Question(i, s, tokens, hit, signal, age, rng.random()))
    return out


def arrivals(n: int, qps: float, burst: float = 1.0, seed: int = 32) -> list[float]:
    """Poisson arrivals with mean rate qps. burst > 1: in each 30 s the first 6 s run at burst*qps."""
    rng, t, out = random.Random(seed), 0.0, []
    quiet = (30 - 6 * burst) / 24
    if quiet <= 0:
        raise ValueError("burst must be below 5")
    while len(out) < n:
        rate = qps * (burst if t % 30 < 6 else quiet)
        t += rng.expovariate(rate)
        out.append(t)
    return out


def _work(q: Question, route: str, a: Assumptions):
    """(service seconds, usd, P(correct), stale) for one question on one concrete route."""
    lag, evidence, seconds, usd = a.index_lag_s, True, a.generate_s, a.usd_output
    if route == "closed_book":
        tokens, evidence = 0, False
    elif route == "rag":
        tokens, evidence = a.rag_tokens, q.retrieved_all
        seconds += a.search_s
        usd += a.usd_search
    else:
        tokens = q.corpus_tokens
    if route == "lc_cached":
        lag = a.prefix_refresh_s * random.Random(f"prefix:{q.qid}").random()   # age of the prefix in use
        seconds += tokens / a.read_tok_per_s / a.cached_speedup
        usd += tokens * a.usd_per_token * (a.cached_price + a.prefix_rebuild_share)
    else:
        seconds += tokens / a.read_tok_per_s
        usd += tokens * a.usd_per_token
    stale = q.update_age_s < lag and evidence
    if q.slice == "no_answer":
        p = a.abstain_base
    elif q.slice == "no_context_needed":
        p = a.base
    else:
        p = a.base if evidence and not stale else 0.0
    return seconds, usd, p * math.exp(-tokens / a.dilution_tokens), stale


def run_route(route: str, questions: list[Question], times: list[float], a: Assumptions = Assumptions(),
              choose=None) -> list[Record]:
    """Serve every question on one route through a FIFO queue with a.servers workers.

    route "hybrid" calls choose(question) -> "rag" | "long_context" for each question. It pays for
    the router and for the search that produced the signal, even when it then picks LC.
    A request that would finish after the timeout is cut there. It is wrong, and it still costs.
    """
    free = [0.0] * a.servers
    heapq.heapify(free)
    out = []
    for q, now in zip(questions, times, strict=True):
        used = choose(q) if route == "hybrid" else route
        seconds, usd, p, stale = _work(q, used, a)
        if route == "hybrid":
            seconds += a.router_s + (a.search_s if used != "rag" else 0.0)
            usd += a.usd_router + (a.usd_search if used != "rag" else 0.0)
        start = max(now, heapq.heappop(free))
        end = min(start + seconds, max(start, now + a.timeout_s))
        heapq.heappush(free, end)
        late = start + seconds - now > a.timeout_s
        out.append(Record(q.qid, q.slice, used, not late and q.u < p, stale and not late, 0,
                          a.timeout_s if late else end - now, usd, late))
    return out
