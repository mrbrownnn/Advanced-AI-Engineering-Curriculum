"""BREAK: starter/bugged_loadtest.py serves every request in a correct order, and misreports.

Measure it, find the cause, and fix it in place. It does not use any of your code.
"""
import numpy as np
import pytest

from bugged_loadtest import BASE_S, PER_AUDIO_S, poisson_arrivals, run

HINT = "HINT: stand at the client with a stopwatch. When does it start and when does it stop?"
ONE = BASE_S + PER_AUDIO_S * 5                      # one request with 5 s of audio


def test_two_requests_at_once():
    got = [s.latency_s for s in run([0.0, 0.0], [5.0, 5.0]).served]
    assert got == pytest.approx([ONE, 2 * ONE]), f"{got}: two clients press the button together. {HINT}"


def test_an_open_batch_makes_the_first_client_wait():
    got = [s.latency_s for s in run([0.0, 1.0], [5.0, 5.0], max_batch=8, window_s=1.5).served]
    cost = BASE_S + 2 * PER_AUDIO_S * 5
    assert got == pytest.approx([1.5 + cost, 0.5 + cost]), f"{got}: work it out by hand. {HINT}"


def test_latency_grows_with_load():
    p50 = [np.median([s.latency_s or 60 for s in run(*poisson_arrivals(rate, 2000), timeout_s=60).served])
           for rate in (0.2, 2.6)]
    assert p50[1] > 2 * p50[0], f"median {p50} s at 7% and at 90% load. {HINT}"


def test_timeouts_appear_when_the_server_is_overloaded():
    r = run([0.0] * 100, [5.0] * 100, timeout_s=10.0)
    late = sum(s.latency_s is None for s in r.served)
    assert late == 100 - int(10.0 / ONE), f"{late} timeouts for 100 requests that arrive together. {HINT}"


def test_work_is_conserved():
    a, d = poisson_arrivals(2.0, 500)
    for batch, window in ((1, 0), (32, 1.0)):
        r = run(a, d, batch, window)
        assert len(r.served) == 500 and r.audio_s == pytest.approx(d.sum()), "HINT: the schedule was right. Keep it."
        assert max(s.batch for s in r.served) <= batch
        assert all(s.finish_s >= s.arrival_s + BASE_S for s in r.served)
