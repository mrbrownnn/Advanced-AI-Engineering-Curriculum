"""From records and telemetry to SLO-goodput and an observed limiter (Lessons 24.3, 24.5). You write this file."""
from __future__ import annotations


def attainment(records, slos: dict, start_s: float, end_s: float) -> dict[str, float]:
    """Per class in `slos`: share of requests that ARRIVED in [start_s, end_s) and met both limits.

    A request that never finished has infinite latency and counts as a miss. A limit that is met
    exactly passes. A class without requests in the window has attainment 1.0.
    """
    raise NotImplementedError("HINT: which requests belong to the window, those that arrived or those that finished?")


def goodput(records, slos: dict, start_s: float, end_s: float) -> float:
    """Requests per second that arrived in the window and met both limits of their class."""
    raise NotImplementedError("HINT: the denominator is time, not requests.")


def replica_goodput(sweep: dict[float, tuple[float, dict[str, float]]], target: float = 0.95) -> float:
    """sweep[rate] = (goodput, attainment). Best goodput among the rates where EVERY class reaches the target.

    0.0 if no rate qualifies.
    """
    raise NotImplementedError("HINT: a replica that fails its SLO contract at a rate has no capacity at that rate.")


def interval(values: list[float], confidence: float = 0.95) -> tuple[float, float]:
    """Student t interval for the mean of independent seeded runs. Needs at least two values."""
    raise NotImplementedError("HINT: the unit is the run, so n is the number of seeds.")


def observed_limiter(telemetry, p95_tpot_s: float, tpot_s: float) -> str:
    """Name what the telemetry points at, by this rule, in this order:

    1. p95 TPOT above the limit: the largest of bandwidth_s, compute_s, network_s -> "bandwidth", "compute", "network".
    2. prefill_busy at least 0.9 -> "prefill".
    3. the larger of blocked_by_kv and blocked_by_scheduler is at least 0.5 -> "kv" or "scheduler".
    4. otherwise "load": the replica is not saturated.
    """
    raise NotImplementedError("HINT: a full queue tells you where requests wait, not yet which change would help.")
