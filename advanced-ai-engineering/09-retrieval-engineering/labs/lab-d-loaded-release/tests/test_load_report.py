"""Lab D: every offered request stays in the denominator."""
import math

import pytest

from load_report import load_report, quantile
from queuesim import poisson_arrivals, simulate

HD = "HINT: requests without an answer are part of the offered population (Lesson 9.6, worked example 2)."


def rec(arrival, latency=None, status="ok"):
    return {"arrival": arrival, "latency_ms": latency, "status": status}


def test_quantile_convention():
    v = [5, 1, 4, 2, 3]
    assert [quantile(v, q) for q in (0.2, 0.21, 0.5, 1.0)] == [1, 2, 3, 5], "HINT: rank ceil(q * n), no interpolation."
    assert quantile(list(range(1, 101)), 0.99) == 99 and quantile([7], 0.01) == 7
    assert quantile([1, math.inf], 0.5) == 1 and quantile([1, math.inf], 0.9) == math.inf
    with pytest.raises(ValueError):
        quantile([], 0.5)


def test_hand_computed_run():
    recs = [rec(0, 10), rec(500, 300), rec(1000, status="timeout"), rec(2000, status="cancelled"), rec(2000, 100)]
    r = load_report(recs, [1.0, 0.5, 0.9, None, None], slo_ms=100)
    assert (r["offered"], r["ok"], r["timeout"], r["cancelled"]) == (5, 3, 1, 1), HD
    assert r["within_slo"] == pytest.approx(0.4), f"10 and 100 ms are inside a 100 ms SLO, out of 5. {HD}"
    assert r["goodput_per_s"] == pytest.approx(1.0), "HINT: 2 good answers over 2 seconds of arrivals."
    assert r["p50_ms"] == 300 and r["p99_ms"] == math.inf, HD
    assert r["delivered_ndcg"] == pytest.approx(0.5), \
        f"(1.0 + 0.5 + 0) / 3: undefined quality is left out, a timeout delivers 0. {HD}"


def test_edge_cases():
    with pytest.raises(ValueError):
        load_report([], [], 100)
    with pytest.raises(ValueError):
        load_report([rec(0, 1)], [], 100)
    one = load_report([rec(5, 1)], [None], 100)
    assert one["goodput_per_s"] is None and one["delivered_ndcg"] is None, "HINT: undefined, not 0."


def test_more_load_never_looks_better():
    p99, inside = [], []
    for rate in (50, 95, 200, 400):
        recs = simulate(poisson_arrivals(rate, 1500, seed=1), [10.0] * 1500, servers=1, timeout_ms=150)
        r = load_report(recs, [1.0] * 1500, slo_ms=100)
        assert r["ok"] + r["timeout"] + r["cancelled"] == 1500
        assert r["delivered_ndcg"] == pytest.approx(r["ok"] / 1500), HD
        p99.append(r["p99_ms"])
        inside.append(r["within_slo"])
    assert p99 == sorted(p99) and p99[-1] == math.inf, f"p99 by load: {p99}. {HD}"
    assert inside == sorted(inside, reverse=True), f"share within SLO by load: {inside}. {HD}"
