"""A complete load report (BREAK). It has ONE real bug.

Same contract as load_report.py. Every count adds up. Feed it runs at rising load, watch
all columns together, then fix it here.
"""
from __future__ import annotations

import math


def quantile(values, q: float) -> float:
    v = sorted(values)
    if not v:
        raise ValueError("no values")
    return v[max(1, math.ceil(q * len(v) - 1e-9)) - 1]


def load_report(records: list[dict], quality: list, slo_ms: float) -> dict:
    n = len(records)
    if n == 0 or len(quality) != n:
        raise ValueError("need one quality value per record, and at least one record")
    lat = [r["latency_ms"] for r in records if r["latency_ms"] is not None]
    span_s = (max(r["arrival"] for r in records) - min(r["arrival"] for r in records)) / 1000
    good = sum(x <= slo_ms for x in lat)
    defined = [(r, q) for r, q in zip(records, quality) if q is not None]
    return {"offered": n,
            "ok": sum(r["status"] == "ok" for r in records),
            "timeout": sum(r["status"] == "timeout" for r in records),
            "cancelled": sum(r["status"] == "cancelled" for r in records),
            "p50_ms": quantile(lat, 0.50) if lat else None, "p99_ms": quantile(lat, 0.99) if lat else None,
            "within_slo": good / n,
            "goodput_per_s": good / span_s if span_s > 0 else None,
            "delivered_ndcg": sum(q for r, q in defined if r["status"] == "ok") / len(defined) if defined else None}
