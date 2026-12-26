import numpy as np
import pytest
from hypothesis import given, strategies as st

from cluster import Job, Policy, bursty_failures, independent_failures, simulate
from economics import best_interval, choose_interval, fit_mtbf, gap_variation, waste

DAY = 86400
HW = "HINT: compare your three terms one by one with the worked example in Lesson 26.6."


def test_worked_example_26_6():
    tau = best_interval(120, DAY)
    assert tau == pytest.approx(4553.7, abs=0.1) and best_interval(15, DAY) == pytest.approx(1609.9, abs=0.1), HW
    assert waste(tau, 120, DAY, 600) == pytest.approx(0.0596, abs=5e-5), HW
    assert waste(best_interval(15, DAY), 15, DAY, 600) == pytest.approx(0.0256, abs=5e-5), HW
    assert waste(100, 10, 1e18, 0) == pytest.approx(0.1), "HINT: without failures only the stall is left."


@given(st.floats(1, 500), st.floats(1e3, 1e6), st.floats(0, 5e3), st.floats(0.2, 5))
def test_no_other_interval_is_better(stall, mtbf, restart, factor):
    tau = best_interval(stall, mtbf)
    assert waste(tau, stall, mtbf, restart) <= waste(tau * factor, stall, mtbf, restart) * (1 + 1e-9), HW


def test_mtbf_uses_the_whole_window():
    assert fit_mtbf([10, 20, 30], 120) == 40, "HINT: the quiet time after the last failure is evidence too."
    assert fit_mtbf([], 500) == 500, "HINT: no failure gives a lower bound, not a division by zero."
    rng = np.random.default_rng(0)
    fits = [fit_mtbf(independent_failures(rng, 8.0, 100.0), 100.0) for _ in range(3000)]
    assert 1 / np.mean([1 / f for f in fits]) == pytest.approx(8, rel=0.03), "HINT: failures over observed time is a rate."


def test_variation_tells_bursts_from_independent_failures():
    assert gap_variation([5, 15, 25, 35]) == 0 and gap_variation([0, 1, 4]) == pytest.approx(0.5), \
        "HINT: leave out the first wait. Then divide by the mean gap."
    rng = np.random.default_rng(1)
    assert gap_variation(independent_failures(rng, 1e4, 3e7)) == pytest.approx(1, abs=0.1), "HINT: about 1."
    assert gap_variation(bursty_failures(rng, 1e4, 3e7)) > 1.5, "HINT: bursts mix short and long gaps."


def test_interval_respects_the_upload_time():
    assert choose_interval(15, DAY, 300) == best_interval(15, DAY), "HINT: uploads keep up, so nothing changes."
    assert choose_interval(15, DAY, 2700) == pytest.approx(2970), \
        "HINT: Lesson 26.6: a 26.8-minute cadence with a 45-minute upload."


def test_simulation_agrees_with_the_formula_when_its_assumptions_hold():
    """Blocking checkpoints: the whole cost is the stall, and the upload takes no time."""
    horizon, mtbf = 60 * DAY, DAY
    w = waste(4553.7, 120, mtbf, 600)
    got = [1 - simulate(Policy(4553.7), Job(stall=120, upload=0, drag=0), independent_failures(
        np.random.default_rng(i), mtbf, horizon), horizon)["useful"] for i in range(30)]
    assert np.mean(got) == pytest.approx(w / (1 + w), rel=0.12), \
        "HINT: the simulation uses your queue. Does an upload of 0 seconds end at once?"
