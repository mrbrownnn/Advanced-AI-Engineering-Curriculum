"""Reference: from records and telemetry to SLO-goodput and an observed limiter (Lessons 24.3, 24.5)."""
from __future__ import annotations

import numpy as np
from scipy import stats


def _good(r, slos):
    return r.ttft_s <= slos[r.kind]["ttft_s"] and r.tpot_s <= slos[r.kind]["tpot_s"]


def _window(records, start_s, end_s):
    return [r for r in records if start_s <= r.arrival_s < end_s]


def attainment(records, slos: dict, start_s: float, end_s: float) -> dict[str, float]:
    out = {}
    for kind in slos:
        hits = [_good(r, slos) for r in _window(records, start_s, end_s) if r.kind == kind]
        out[kind] = sum(hits) / len(hits) if hits else 1.0
    return out


def goodput(records, slos: dict, start_s: float, end_s: float) -> float:
    return sum(_good(r, slos) for r in _window(records, start_s, end_s)) / (end_s - start_s)


def replica_goodput(sweep: dict[float, tuple[float, dict[str, float]]], target: float = 0.95) -> float:
    return max((g for g, a in sweep.values() if min(a.values()) >= target), default=0.0)


def interval(values: list[float], confidence: float = 0.95) -> tuple[float, float]:
    n = len(values)
    if n < 2:
        raise ValueError("one run has no spread")
    mean = float(np.mean(values))
    half = float(stats.t.ppf((1 + confidence) / 2, n - 1) * np.std(values, ddof=1) / n**0.5)
    return mean - half, mean + half


def observed_limiter(telemetry, p95_tpot_s: float, tpot_s: float) -> str:
    t = telemetry
    if p95_tpot_s > tpot_s:
        terms = {"bandwidth": t.bandwidth_s, "compute": t.compute_s, "network": t.network_s}
        return max(terms, key=terms.__getitem__)
    if t.prefill_busy >= 0.9:
        return "prefill"
    blocked = {"kv": t.blocked_by_kv, "scheduler": t.blocked_by_scheduler}
    top = max(blocked, key=blocked.__getitem__)
    return top if blocked[top] >= 0.5 else "load"
