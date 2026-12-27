"""Intervals, delay and identification."""
import numpy as np
import pytest

from evidence import identify, measure_delay, phase_lag_deg, trials_needed, wilson
from sim import CONTROL_PERIOD, NOMINAL, PSEUDO_REAL, identification_log

HW = "HINT: Lesson WM6.2: the centre moves toward 0.5 and the whole formula is divided by 1 + z^2/n."


def test_wilson_worked_numbers():
    assert wilson(14, 20) == pytest.approx((0.481, 0.855), abs=1e-3), HW
    assert wilson(7, 20) == pytest.approx((0.18, 0.57), abs=5e-3), HW
    low, high = wilson(20, 20)
    assert high == pytest.approx(1.0) and 0.8 < low < 0.9, "HINT: 20 of 20 is not proof of 100%."
    assert wilson(0, 20)[1] == pytest.approx(1 - low), "HINT: success and failure are symmetric."


def test_trials_needed():
    n = trials_needed(0.7, 0.1)
    assert 70 <= n <= 85, f"got {n}. HINT: Lesson WM6.2 expects about 80."
    for p, h in ((0.7, 0.1), (0.95, 0.05), (0.5, 0.2)):
        n = trials_needed(p, h)
        width = [(b - a) / 2 for a, b in (wilson(p * n, n), wilson(p * (n - 1), n - 1))]
        assert width[0] <= h < width[1], "HINT: the smallest n is enough, and n - 1 is not."


def test_phase_lag():
    assert phase_lag_deg(2.0, 0.04) == pytest.approx(28.8), "HINT: Lesson WM6.2, worked example."


@pytest.mark.parametrize("delay", [0, 1, 2, 5])
def test_measured_delay(delay):
    for seed in range(4):
        u, v = identification_log({**PSEUDO_REAL, "latency": delay}, seed)
        assert measure_delay(u, v) == delay, "HINT: a command moves the velocity change, not the velocity itself."


@pytest.mark.parametrize("config", [NOMINAL, PSEUDO_REAL, {**PSEUDO_REAL, "friction": 0.15, "mass": 0.7},
                                    {**NOMINAL, "mass": 0.3}])
def test_identification_recovers_the_parameters(config):
    clean = {**config, "noise": 0.0}
    u, v = identification_log(clean, 1)
    friction, mass = identify(u, v, int(config["latency"]), CONTROL_PERIOD)
    assert (friction, mass) == pytest.approx((config["friction"], config["mass"]), rel=1e-6), \
        "HINT: without noise the fit is exact. Check the delay, the sign of friction, and which periods you keep."
    fits = np.array([identify(*identification_log(config, s), int(config["latency"]), CONTROL_PERIOD) for s in range(6)])
    assert np.abs(fits / [config["friction"], config["mass"]] - 1).max() < 0.25, "HINT: use every sliding period."
