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
    raise NotImplementedError("HINT: STAGES names the two events of each stage.")


def turn_ms(trace) -> float:
    """User-perceived latency: last speech sound to first sample heard (Lesson 13.1)."""
    raise NotImplementedError("HINT: the user's clock starts at the last speech sound.")


def percentile(values, q: float) -> float:
    """Nearest rank: the smallest value with at least a fraction q of the values at or below it."""
    raise NotImplementedError("HINT: sort, then take rank ceil(q * n), counted from 1.")


def summarize(traces) -> dict:
    """Latency over the turns that were not cut, and the cut-off count beside it.

    Keys: n (all turns), cut, turn_p50, turn_p95, stage_p50 and stage_p95 (dicts),
    sum_stage_p50, sum_stage_p95, share_p50 (each stage's median over the sum of medians).
    Turn percentiles come from per-turn latencies, never from stage percentiles.
    """
    raise NotImplementedError("HINT: drop cut turns first, then compute one latency per turn before any percentile.")


def rank_savings(traces, saved_ms: dict) -> list[tuple[str, float]]:
    """Rank proposals {stage: ms it would remove} by the fall in median turn latency.

    A stage cannot go below 0 ms, so a proposal removes at most what that turn spent there.
    Return (stage, fall in p50) pairs, largest first. Cut turns do not count.
    """
    raise NotImplementedError("HINT: apply the saving to every turn, capped at that turn's stage, then take the median again.")
