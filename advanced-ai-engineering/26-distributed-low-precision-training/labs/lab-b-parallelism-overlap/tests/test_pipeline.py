import pytest
from hypothesis import given, settings, strategies as st

from pipeline import bubble, idle_fraction, peak_in_flight, simulate_1f1b, stage_order

HDEP = "HINT: a task needs a free stage and its input. Check both for the task that starts too early or too late."


def test_worked_example_26_3():
    assert bubble(8, 32) == 0.21875 and bubble(8, 32, 2) == 0.109375, "HINT: (p - 1) / (m v)."
    assert idle_fraction(bubble(8, 32)) == pytest.approx(0.1795, abs=1e-4), "HINT: the denominator is elapsed time."
    assert idle_fraction(bubble(8, 32, 2)) == pytest.approx(0.0986, abs=1e-4), "HINT: the denominator is elapsed time."


def test_order_of_the_first_and_last_stage():
    assert stage_order(2, 3, 3) == [("F", 0), ("B", 0), ("F", 1), ("B", 1), ("F", 2), ("B", 2)], \
        "HINT: the last stage can go backward at once."
    assert stage_order(0, 3, 4)[:5] == [("F", 0), ("F", 1), ("F", 2), ("B", 0), ("F", 3)], "HINT: p forwards first."
    assert stage_order(0, 4, 2) == [("F", 0), ("F", 1), ("B", 0), ("B", 1)], "HINT: there may be fewer microbatches."


@settings(max_examples=40, deadline=None)
@given(st.integers(1, 6), st.integers(1, 10), st.integers(1, 4), st.integers(1, 4))
def test_balanced_schedule_matches_the_formula(p, m, f, b):
    slots = simulate_1f1b([f] * p, [b] * p, m)
    assert len(slots) == 2 * p * m, "HINT: every stage runs every microbatch forward and backward."
    span = max(s.end for s in slots)
    assert 1 - m * (f + b) / span == pytest.approx(idle_fraction(bubble(p, m))), HDEP
    for k in range(p):
        assert peak_in_flight(slots, k) == min(p - k, m), "HINT: 1F1B caps the microbatches in flight by stage."


@settings(max_examples=40, deadline=None)
@given(st.lists(st.tuples(st.floats(0.5, 3), st.floats(0.5, 3)), min_size=2, max_size=5), st.integers(1, 6),
       st.floats(0, 2))
def test_dependencies_hold_when_stages_differ(times, m, hop):
    slots = simulate_1f1b([t[0] for t in times], [t[1] for t in times], m, hop)
    at = {(s.stage, s.kind, s.micro): s for s in slots}
    last = len(times) - 1
    for s in slots:
        if s.kind == "F" and s.stage > 0:
            assert s.start >= at[s.stage - 1, "F", s.micro].end + hop - 1e-9, HDEP
        if s.kind == "B":
            before = at[s.stage + 1, "B", s.micro].end + hop if s.stage < last else at[last, "F", s.micro].end
            assert s.start >= before - 1e-9, HDEP
    for k in range(last + 1):
        mine = sorted((s for s in slots if s.stage == k), key=lambda s: s.start)
        assert all(a.end <= b.start + 1e-9 for a, b in zip(mine, mine[1:])), "HINT: one stage does one thing at a time."


def test_a_slow_stage_sets_the_clock():
    def cost(m):
        return max(s.end for s in simulate_1f1b([1, 1, 1.25, 1], [2, 2, 2.5, 2], m))

    assert cost(65) - cost(64) == pytest.approx(3.75), "HINT: more microbatches cannot hide the slowest stage."
    # Two stages, one microbatch, hop 1: F 1, hop, F 1, B 2, hop, B 2.
    assert max(s.end for s in simulate_1f1b([1, 1], [2, 2], 1, hop=1)) == 8, "HINT: a transfer in both directions."
