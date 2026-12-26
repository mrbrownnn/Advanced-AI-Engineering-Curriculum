"""Provided. Seeded requests, the colocated baseline, and goodput."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from engine import EngineJob, Times, run_replica


@dataclass(frozen=True)
class Request:
    rid: int
    arrival_s: float
    prompt_tokens: int       # the full context, with the history
    prefill_tokens: int      # tokens that must be computed (the prefill side has the rest)
    cached_tokens: int       # tokens whose KV the decode side already holds
    output_tokens: int


def make_trace(rate, duration_s, mean_prompt, seed, output_tokens=100, cached_fraction=0.0) -> list[Request]:
    """Poisson arrivals. Prompt lengths are uniform in mean +- 50%. The cached part is on both sides."""
    rng = np.random.default_rng(seed)
    t, out = 0.0, []
    while True:
        t += float(rng.exponential(1 / rate))
        if t >= duration_s:
            return out
        n = int(rng.integers(mean_prompt // 2, mean_prompt * 3 // 2 + 1))
        cached = int(n * cached_fraction)
        out.append(Request(len(out), t, n, n - cached, cached, output_tokens))


def make_sessions(session_rate, duration_s, seed, turns=6, first=2000, new=600, think_s=8.0,
                  output_tokens=100, decode_side_keeps_history=False) -> list[Request]:
    """Multi-turn chats. Each turn adds `new` tokens to the context. The prefill side keeps the history."""
    rng = np.random.default_rng(seed)
    t, raw = 0.0, []
    while True:
        t += float(rng.exponential(1 / session_rate))
        if t >= duration_s:
            break
        at = t
        for k in range(turns):
            history = first + (k - 1) * new if k else 0
            raw.append((at, history + (new if k else first), history))
            at += think_s * float(rng.uniform(0.5, 1.5))
    raw = sorted(r for r in raw if r[0] < duration_s)
    return [Request(i, at, n, n - h, h if decode_side_keeps_history else 0, output_tokens)
            for i, (at, n, h) in enumerate(raw)]


@dataclass
class Outcome:
    rid: int
    ttft_s: float
    tpot_s: float
    parts: dict              # TTFT decomposition; the values add up to ttft_s


def simulate_colocated(requests, replicas: int, chunk_tokens: int, times: Times = Times()) -> list[Outcome]:
    """Every replica does both phases. Requests are dealt out in turn."""
    jobs = [EngineJob(r.rid, r.arrival_s, r.prefill_tokens, r.output_tokens) for r in requests]
    for i in range(replicas):
        run_replica(jobs[i::replicas], chunk_tokens, times)
    return [Outcome(j.rid, j.first_s - j.ready_s, (j.finish_s - j.first_s) / max(1, j.output_tokens - 1),
                    {"admit_wait": j.admit_s - j.ready_s, "prefill_in_chunks": j.first_s - j.admit_s}) for j in jobs]


def goodput(outcomes, ttft_slo_s: float, tpot_slo_s: float, window_s: float) -> float:
    """Requests per second of the arrival window that met both limits."""
    return sum(o.ttft_s <= ttft_slo_s and o.tpot_s <= tpot_slo_s for o in outcomes) / window_s


def mean_parts(outcomes) -> dict:
    """E[TTFT] split into its parts, in ms."""
    return {k: round(1000 * sum(o.parts[k] for o in outcomes) / len(outcomes), 1) for k in outcomes[0].parts}
