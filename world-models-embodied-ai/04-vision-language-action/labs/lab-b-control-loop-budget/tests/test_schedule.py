"""The control loop: rates, idle time, and the age of observations."""
import pytest
from hypothesis import given, settings, strategies as st

from schedule import Chunk, action_times, run, summary

CALLS = st.lists(st.floats(0.01, 2.0), min_size=2, max_size=20)


def test_blocking_worked_example():
    s = summary(run([0.9] * 2000, 8, 10, "blocking"), 8, 10)
    assert s["rate"] == pytest.approx(8 / 1.7, rel=1e-3), "HINT: the arm waits for a whole call after every chunk."
    assert s["late_share"] == 1, "HINT: under blocking execution every later chunk leaves a gap."
    assert s["idle_share"] == pytest.approx(0.9 / 1.7, rel=1e-3), "HINT: idle time over the whole time."


def test_overlapped_worked_example():
    c = run([0.9] * 2000, 8, 10, "overlapped")
    assert c[1].idle == pytest.approx(0.1), "HINT: the call takes 0.9 s and the chunk covers 0.8 s of it."
    s = summary(c, 8, 10)
    assert s["rate"] == pytest.approx(8 / 0.9, rel=1e-3), "HINT: calls run back to back here."
    assert s["max_age"] == pytest.approx(1.7), "HINT: age at the end of the last action of a chunk."
    assert s["late_per_minute"] == pytest.approx(60 / 0.9, rel=2e-3), "HINT: one late chunk every 0.9 s."


def test_fast_calls_keep_the_controller_rate():
    c = run([0.14] * 50, 8, 10, "overlapped")
    s = summary(c, 8, 10)
    assert s["rate"] == pytest.approx(10) and s["late_share"] == 0, \
        "HINT: a chunk that is ready early waits for the running one."
    assert c[0] == Chunk(0.0, 0.14, 0.14, 0.0), "HINT: the first chunk pays one call and counts no idle time."


def test_a_late_start_of_the_call_gives_fresher_actions():
    early = summary(run([0.14] * 200, 8, 10, "overlapped"), 8, 10)
    late = summary(run([0.14] * 200, 8, 10, "overlapped", lead=0.2), 8, 10)
    assert late["late_share"] == 0 and late["max_age"] == pytest.approx(1.0), \
        "HINT: with a lead of 0.2 s the frame is 0.2 s old when the chunk starts."
    assert early["max_age"] == pytest.approx(1.6), "HINT: with no lead the frame is one chunk old at the start."
    short = run([0.14] * 5, 8, 10, "overlapped", lead=0.1)
    assert short[1].idle == pytest.approx(0.04), "HINT: a lead below the call time leaves a gap."


def test_action_times():
    observed, executed = action_times([Chunk(0, 1, 1, 0), Chunk(1, 2, 2, 0)], 2, 4)
    assert observed == [0, 0, 1, 1] and executed == [1, 1.25, 2, 2.25], "HINT: actions of a chunk are 1 / hz apart."
    s = summary([Chunk(0, 1, 1, 0), Chunk(1, 2, 2, 0.5)], 2, 4)
    assert s["mean_age"] == pytest.approx(1.125) and s["max_age"] == pytest.approx(1.5), \
        "HINT: mean over all actions at their start, maximum at an action's end."
    assert s["late_share"] == 1 and s["rate"] == pytest.approx(4 / 1.5), "HINT: the clock ends with the last action."


@settings(max_examples=80, deadline=None)
@given(CALLS, st.integers(1, 16), st.sampled_from([5, 10, 50]), st.sampled_from(["blocking", "overlapped"]),
       st.sampled_from([None, 0.0, 0.05, 0.5, 9.0]))
def test_invariants(calls, chunk, hz, mode, lead):
    c = run(calls, chunk, hz, mode, lead)
    assert len(c) == len(calls)
    for call, x in zip(calls, c):
        assert x.ready == pytest.approx(x.observed + call) and x.start >= x.ready - 1e-9, \
            "HINT: an action cannot start before its call is done."
    for a, b in zip(c, c[1:]):
        end = a.start + chunk / hz
        assert b.start >= end - 1e-9 and b.idle == pytest.approx(b.start - end, abs=1e-9), \
            "HINT: a new chunk waits for the running one, and idle is the gap between them."
        assert b.observed >= a.ready - 1e-9, "HINT: only one call runs at a time."
        assert b.observed >= a.start - 1e-9, "HINT: even a long lead cannot start before the current chunk."
    with pytest.raises(ValueError):
        run(calls, chunk, hz, "async")
