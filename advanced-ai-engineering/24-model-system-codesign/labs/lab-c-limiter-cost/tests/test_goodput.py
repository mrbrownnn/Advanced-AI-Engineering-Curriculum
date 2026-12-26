"""Windows, denominators, intervals, and the observed limiter on a simulated replica."""
import math
from dataclasses import replace

import pytest

from engine import Record, Telemetry, simulate
from goodput import attainment, goodput, interval, observed_limiter, replica_goodput
from world import GQA, SLOS, fixed_stream, mixed_stream

INF = math.inf


def rec(kind="chat", arrival=10.0, ttft=0.5, tpot=0.03):
    return Record(kind, arrival, ttft, tpot)


def test_attainment_per_class():
    rs = [rec(), rec(ttft=0.8, tpot=0.040), rec(ttft=0.9), rec(tpot=0.05), rec("documents", ttft=5.0, tpot=0.05)]
    assert attainment(rs, SLOS, 0, 100) == {"chat": 0.5, "documents": 1.0}, \
        "HINT: each class has its own limits, both must hold, and meeting a limit exactly passes."
    assert attainment(rs[:1], SLOS, 0, 100)["documents"] == 1.0


def test_unfinished_requests_are_misses():
    rs = [rec(), rec(ttft=INF, tpot=INF), rec(tpot=INF)]
    assert attainment(rs, SLOS, 0, 100)["chat"] == pytest.approx(1 / 3), "HINT: dropping them hides the overload."
    assert goodput(rs, SLOS, 0, 10.5) == pytest.approx(1 / 10.5)


def test_window_is_by_arrival():
    rs = [rec(arrival=4.99), rec(arrival=5.0), rec(arrival=14.9), rec(arrival=15.0)]
    assert goodput(rs, SLOS, 5, 15) == pytest.approx(0.2), "HINT: [start, end) by arrival, per second of window."


def test_replica_goodput_needs_every_class():
    sweep = {1.0: (1.0, {"chat": 1.0, "documents": 1.0}), 2.0: (1.95, {"chat": 0.99, "documents": 0.95}),
             3.0: (2.7, {"chat": 1.00, "documents": 0.92})}
    assert replica_goodput(sweep) == 1.95, "HINT: more good requests per second do not excuse a failing class."
    assert replica_goodput({3.0: sweep[3.0]}) == 0.0


def test_interval():
    low, high = interval([1.0, 2.0, 3.0])
    assert (low, high) == (pytest.approx(2 - 2.4841, abs=1e-3), pytest.approx(2 + 2.4841, abs=1e-3)), \
        "HINT: three runs, two degrees of freedom, sample standard deviation."
    assert interval([2.0, 2.0]) == (2.0, 2.0)


TEL = Telemetry(100, 0.9, 0.1, 0.9, 0.0, 0.03, 0.01, 0.005, 0.04)


def test_observed_limiter_rule():
    assert observed_limiter(TEL, 0.039, 0.040) == "scheduler"
    assert observed_limiter(TEL, 0.041, 0.040) == "bandwidth", "HINT: slow steps come first, waiting second."
    assert observed_limiter(replace(TEL, network_s=0.05), 0.041, 0.040) == "network"
    assert observed_limiter(replace(TEL, blocked_by_kv=0.95), 0.03, 0.04) == "kv"
    assert observed_limiter(replace(TEL, prefill_busy=0.95), 0.03, 0.04) == "prefill", \
        "HINT: requests that wait for prefill also hold slots."
    assert observed_limiter(replace(TEL, blocked_by_scheduler=0.2), 0.03, 0.04) == "load"


def saturated(c, cap):
    records, tel = simulate(c, fixed_stream(30, 60, 1), cap, None, 25.0, 60.0)
    tpots = sorted(r.tpot_s for r in records if r.tpot_s < INF)
    return tel, tpots[int(0.95 * len(tpots))]


def test_limiter_moves_with_the_cap():
    assert observed_limiter(*saturated(GQA, 64), 0.040) == "scheduler"
    assert observed_limiter(*saturated(GQA, 256), 0.040) == "kv", "HINT: the head of the queue now waits for memory."
    slow = replace(GQA, hbm_bytes_per_s=12e12)
    assert observed_limiter(*saturated(slow, 256), 0.040) == "bandwidth"


def test_overload_lowers_attainment():
    got = {}
    for rate in (1, 12):
        records, _ = simulate(GQA, mixed_stream(rate, 120, 0), 128, 512, 20.0, 120.0)
        got[rate] = min(attainment(records, SLOS, 20, 100).values())
    assert got[1] > 0.95 > 0.6 > got[12], "HINT: count the requests that never finished."
