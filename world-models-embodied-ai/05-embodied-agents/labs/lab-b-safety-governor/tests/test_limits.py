import pytest

from limits import separation, speed_limit, stopping_distance, watchdog_limit


def test_worked_examples():
    assert stopping_distance(1.0, 0.1, 2.0) == pytest.approx(0.35), "HINT: 0.1 m of reaction and 0.25 m of braking."
    assert separation(1.0, 0.1, 2.0, 1.0) == pytest.approx(0.95), "HINT: the person walks during reaction AND braking."
    assert speed_limit(0.1, 2.0, 1.0, 0.2) == pytest.approx(1.6)
    assert speed_limit(0.4, 2.0, 1.0, 0.2) == pytest.approx(1.1596, abs=1e-4)
    assert speed_limit(0.1, 2.0, 1.0, 0.2, v_h=1.0) == pytest.approx(0.859, abs=1e-3), \
        "HINT: the braking time also depends on the robot's own speed."


@pytest.mark.parametrize("t_r,a,d,m,v_h", [(0.1, 2, 1, 0.2, 1.0), (0.3, 1, 2, 0.5, 1.6), (0.05, 5, 0.6, 0.1, 0.0)])
def test_the_limit_uses_the_whole_budget(t_r, a, d, m, v_h):
    v = speed_limit(t_r, a, d, m, v_h)
    assert v > 0 and separation(v, t_r, a, v_h) == pytest.approx(d - m), "HINT: put the limit back into separation()."


def test_no_safe_speed():
    assert speed_limit(0.5, 2.0, 1.0, 0.2, v_h=1.6) == 0.0, "HINT: the person arrives before braking starts."
    assert speed_limit(0.5, 2.0, 1.0, 0.2, v_h=2.0) == 0.0


def test_watchdog_limit_comes_from_distance():
    age = watchdog_limit(1.0, 2.0, 1.0, 0.2, other_delays=0.03)
    assert stopping_distance(1.0, age + 0.03, 2.0) == pytest.approx(0.8), "HINT: age plus the other delays is t_r."
    assert watchdog_limit(1.6, 2.0, 1.0, 0.2, 0.0) == pytest.approx(0.1), "HINT: a faster robot needs a shorter limit."
    assert watchdog_limit(3.0, 2.0, 1.0, 0.2, 0.0) == 0.0, "HINT: braking alone is already too long."
