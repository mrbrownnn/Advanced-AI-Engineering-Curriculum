import numpy as np
import pytest

import canary
import sizing
import traffic


def test_lesson_sample_sizes():
    assert sizing.n_per_arm(0.96, 0.94) == 1861, "HINT: §09 reference checks; round up."
    assert sizing.n_per_arm(0.997, 0.987) == 1242
    assert sizing.n_per_arm(0.95, 0.93) == 2210
    assert sizing.n_canary(0.95, 0.93, 19) == 1327, "HINT: which variance is divided by r?"
    assert sizing.n_canary(0.997, 0.987, 99) == 1010
    with pytest.raises(ValueError):
        sizing.n_per_arm(0.9, 0.9)


def test_durations_and_schedule():
    rate = sizing.graded_rate(30, 0.01, 0.05)
    assert rate == pytest.approx(0.015)
    assert sizing.duration_s(1861, rate, 1861, rate) / 3600 == pytest.approx(34.46, abs=0.01)
    assert sizing.duration_s(100, 1.0, 5000, 10.0) == 500, "HINT: both arms need their counts."
    assert sizing.design_effect(4, 0.3) == pytest.approx(1.9)
    assert sizing.latest_safe_start(60, [4, 6, 8, 16, 12]) == 14
    assert sizing.latest_safe_start(90, [4, 6, 8, 16, 12]) == 44
    assert sizing.latest_safe_start(20, [3, 5, 7, 13, 10]) == -18


def test_bounds_and_gates():
    d, lo, hi = canary.wald_bounds(930, 1000, 950, 1000)
    se = np.sqrt(0.93 * 0.07 / 1000 + 0.95 * 0.05 / 1000)
    assert (d, lo, hi) == pytest.approx((-0.02, -0.02 - 1.96 * se, -0.02 + 1.96 * se), abs=1e-5)
    assert canary.stop_fires(-0.001) and not canary.stop_fires(0.0)
    assert canary.ramp_passes(-0.02, 0.02) and not canary.ramp_passes(-0.0201, 0.02)


def test_fixed_horizon_table():
    detect, _ = canary.simulate_rates(2210, 2210, 0.93, 0.95, 0.02, 100_000, np.random.default_rng(1))
    short, _ = canary.simulate_rates(240, 240, 0.93, 0.95, 0.02, 100_000, np.random.default_rng(1))
    false, ramp = canary.simulate_rates(2210, 2210, 0.95, 0.95, 0.02, 100_000, np.random.default_rng(1))
    assert detect == pytest.approx(0.801, abs=0.006)
    assert short == pytest.approx(0.146, abs=0.006), "HINT: short is weak, not blind."
    assert false == pytest.approx(0.025, abs=0.003)
    assert ramp == pytest.approx(0.862, abs=0.006), "HINT: the ramp gate is not the stop rule."


def test_looks():
    rng = np.random.default_rng(2)
    many = canary.simulate_looks(221, 10, 0.95, 0.95, 60_000, rng)
    adjusted = canary.simulate_looks(221, 10, 0.95, 0.95, 60_000, rng, alpha_per_look=0.005)
    power = canary.simulate_looks(221, 10, 0.93, 0.95, 60_000, rng, alpha_per_look=0.005)
    assert many == pytest.approx(0.097, abs=0.007), "HINT: any look can stop; data accumulate."
    assert adjusted == pytest.approx(0.012, abs=0.003)
    assert power == pytest.approx(0.580, abs=0.012)


def test_session_analysis():
    rng = np.random.default_rng(3)
    a = traffic.session_counts(rng, 6000, 500, 4, 0.95, 0.3)
    b = traffic.session_counts(rng, 6000, 500, 4, 0.95, 0.3)
    by_session = canary.stop_fires(canary.session_bounds(a, b, 4)[2]).mean()
    by_row = canary.stop_fires(canary.row_bounds(a, b, 4)[2]).mean()
    assert by_session == pytest.approx(0.025, abs=0.008), "HINT: how many independent units are there?"
    assert by_row > 0.055, "HINT: the row analysis should look overconfident here."
    d, lo, hi = canary.session_bounds([4, 4, 2, 4], [4, 4, 4, 4], 4)
    assert d == pytest.approx(-0.125)
    assert hi - lo == pytest.approx(2 * 1.96 * 0.125, abs=1e-3), "HINT: sample variance, ddof=1."


def test_concurrent_control_removes_the_mix_shift():
    r = canary.compare_log(traffic.shift_log(5, n=40_000))
    assert r["before_after"] < -0.015, "HINT: compare canary with traffic from before the rollout."
    assert abs(r["concurrent"]) < 0.008, "HINT: compare arms that ran at the same time."
