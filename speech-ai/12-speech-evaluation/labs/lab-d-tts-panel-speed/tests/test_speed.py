"""Throughput and percentiles against Lesson 12.7."""
import math
import random

import pytest

from speed import can_estimate, latency_summary, nearest_rank, rtfx, session_exposure

LAT = [180, 185, 190, 190, 195, 200, 200, 205, 210, 210, 215, 220, 225, 230, 240, 250, 260, 300, 650, 1400]


def test_rtfx():
    assert rtfx(3600, 90) == 40 and rtfx(600, 48) == 12.5, "HINT: audio over processing. RTF is the inverse."


def test_nearest_rank():
    v = random.Random(0).sample(LAT, 20)
    assert nearest_rank(v, 0.95) == 650, "HINT: sort, then rank ceil(0.95 * 20) = 19, counted from 1."
    assert nearest_rank(v, 0.5) == 210, "HINT: nearest rank gives rank 10. Only the textbook median averages."
    assert nearest_rank(v, 0.96) == 1400, "HINT: rank 19.2 goes up to 20, not to the nearest integer."
    assert nearest_rank(v, 0.99) == nearest_rank(v, 1.0) == 1400


def test_can_estimate():
    assert not can_estimate(0.99, 20) and can_estimate(0.99, 1000) and not can_estimate(0.99, 999), \
        "HINT: count the requests above the percentile."
    assert can_estimate(0.5, 20) and not can_estimate(0.95, 199) and can_estimate(0.95, 200)


def test_timeouts_stay_in_the_distribution():
    s = latency_summary([1.0] * 940 + [None] * 60)
    assert s["n"] == 1000 and s["timeouts"] == 60, "HINT: count every request that was sent."
    assert s["p50"] == 1.0 and s["p95"] == math.inf, "HINT: the slowest 6% never finished. Where is rank 950?"


def test_small_samples_give_no_tail():
    s = latency_summary(LAT)
    assert s["p50"] == 210 and s["p95"] is None and s["p99"] is None, "HINT: p99 of 20 requests is just the maximum."


def test_session_exposure():
    assert session_exposure(0.99, 30) == pytest.approx(0.2603, abs=1e-4), "HINT: 1 minus the chance of no slow turn."
    assert session_exposure(0.99, 100) == pytest.approx(0.6340, abs=1e-4)
