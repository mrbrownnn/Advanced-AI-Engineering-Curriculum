"""From traces to a latency budget. You write the functions; times are ms."""
from __future__ import annotations

import math

# stage -> (event that starts it, event that ends it)
STAGES = {"uplink": ("user_end", "heard_end"), "eot": ("heard_end", "endpoint"),
          "asr": ("endpoint", "asr_final"), "ttft": ("asr_final", "first_token"),
          "chunk": ("first_token", "first_chunk"), "ttfa": ("first_chunk", "first_audio"),
          "downlink": ("first_audio", "client_audio"), "playout": ("client_audio", "played")}


def stage_ms(trace) -> dict:
    """Duration of each stage of one finished turn, in the order of STAGES."""
    return {name: trace.t[end] - trace.t[start] for name, (start, end) in STAGES.items()}


def turn_ms(trace) -> float:
    """User-perceived latency: last speech sound to first sample heard (Lesson 13.1)."""
    return trace.t["played"] - trace.t["user_end"]


def percentile(values, q: float) -> float:
    """Nearest rank: the smallest value with at least a fraction q of the values at or below it."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q * len(ordered) - 1e-9) - 1)]


def summarize(traces) -> dict:
    """Latency over the turns that were not cut, and the cut-off count beside it.

    Keys: n (all turns), cut, turn_p50, turn_p95, stage_p50 and stage_p95 (dicts),
    sum_stage_p50, sum_stage_p95, share_p50 (each stage's median over the sum of medians).
    Turn percentiles come from per-turn latencies, never from stage percentiles.
    """
    kept = [t for t in traces if not t.cut]
    stages = [stage_ms(t) for t in kept]
    p50 = {s: percentile([d[s] for d in stages], 0.50) for s in STAGES}
    p95 = {s: percentile([d[s] for d in stages], 0.95) for s in STAGES}
    turns = [turn_ms(t) for t in kept]
    return {"n": len(traces), "cut": len(traces) - len(kept),
            "turn_p50": percentile(turns, 0.50), "turn_p95": percentile(turns, 0.95),
            "stage_p50": p50, "stage_p95": p95,
            "sum_stage_p50": sum(p50.values()), "sum_stage_p95": sum(p95.values()),
            "share_p50": {s: v / sum(p50.values()) for s, v in p50.items()}}


def rank_savings(traces, saved_ms: dict) -> list[tuple[str, float]]:
    """Rank proposals {stage: ms it would remove} by the fall in median turn latency.

    A stage cannot go below 0 ms, so a proposal removes at most what that turn spent there.
    Return (stage, fall in p50) pairs, largest first. Cut turns do not count.
    """
    kept = [t for t in traces if not t.cut]
    base = percentile([turn_ms(t) for t in kept], 0.50)
    falls = [(s, base - percentile([turn_ms(t) - min(ms, stage_ms(t)[s]) for t in kept], 0.50))
             for s, ms in saved_ms.items()]
    return sorted(falls, key=lambda pair: -pair[1])
