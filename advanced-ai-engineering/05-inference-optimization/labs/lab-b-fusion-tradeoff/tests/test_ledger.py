"""The ledger against Lesson 5.2 numbers, and the rollback rule."""
import numpy as np
import pytest

from ledger import Device, Plan, break_even_calls, decide, ledger, traffic_us, unexplained_us

HL = "HINT: redo the Lesson 5.2 worked example by hand, term by term, with units."


def test_worked_example_large_and_tiny():
    d = Device()
    assert traffic_us(8e6, d) == pytest.approx(20), HL
    for n, before, after in [(1e6, 36, 18), (1e3, 16.02, 8.01)]:
        assert ledger(Plan(2, 8 * n), d)["total"] == pytest.approx(before), HL
        assert ledger(Plan(1, 4 * n), d)["total"] == pytest.approx(after), HL
    assert unexplained_us(30, Plan(1, 4e6), d) == pytest.approx(12), HL


def test_spill_schedule_and_compile_terms():
    d = Device(launch_us=1, bandwidth_gb_s=1, compile_us=500, register_bytes=1000, slots=8, wave_us=3)
    t = ledger(Plan(launches=2, bytes_moved=4000, instances=17, live_bytes=1500, compiles=2), d, calls=10)
    assert t["launch"] == 2 and t["traffic"] == pytest.approx(4), HL
    assert t["spill"] == pytest.approx(17), \
        "HINT: every instance spills its own overflow, and a spilled value is needed again later."
    assert t["schedule"] == 9, "HINT: a partly filled wave takes a whole wave."
    assert t["compile"] == pytest.approx(100), "HINT: compile once, divide by the calls that reuse it."
    assert t["total"] == pytest.approx(132), HL
    small = ledger(Plan(1, 0, instances=4, live_bytes=1000), d)
    assert small["spill"] == 0, "HINT: values that just fit do not spill."


def test_break_even_is_the_first_winning_call():
    d = Device(compile_us=100)
    unfused, fused = Plan(2, 0), Plan(1, 0, compiles=1)        # saves 8 us per call
    n = break_even_calls(unfused, fused, d)
    assert n == 13, "HINT: 100 us of compile is paid back at 8 us per call."
    assert ledger(fused, d, n)["total"] < ledger(unfused, d, n)["total"], "HINT: check your answer in the ledger."
    exact = break_even_calls(unfused, fused, Device(compile_us=80))
    assert exact == 11, "HINT: a tie is not a win."
    assert break_even_calls(fused, unfused, Device(compile_us=0)) is None, "HINT: some candidates never win."
    assert break_even_calls(Plan(1, 0, compiles=1), Plan(2, 0), Device(compile_us=4)) is None, \
        "HINT: cheaper to compile does not help when every call costs more."


def test_decide_uses_pairs_and_admits_doubt():
    rng = np.random.default_rng(1)
    drift = np.exp(rng.normal(0, 1.0, 30))                       # shared by both arms of a pair
    base = 100 * drift
    assert decide(base, base * 0.85) == "keep", \
        "HINT: the machine drifts between pairs. Compare inside a pair."
    assert decide(base, base * 1.02) == "rollback", "HINT: a slower candidate must be rolled back."
    assert decide(base, base * 0.98) == "rollback", "HINT: a saving below the practical threshold is not enough."
    noisy = base * np.where(np.arange(30) % 2, 0.7, 1.2)
    assert decide(base, noisy) == "inconclusive", "HINT: an interval that straddles the threshold decides nothing."
    spike = base * 0.85
    spike[:3] *= 50
    assert decide(base, spike) == "keep", "HINT: the rule is about the median, so a few stalls do not flip it."
