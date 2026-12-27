import numpy as np
import pytest
from debounce import VadParams
from eot import matched_fixed_delay, threshold_for_share, two_speed_delays


def test_two_speeds():
    assert two_speed_delays([0.9, 0.5, 0.2], 0.5, 100, 1200) == [100, 100, 1200], \
        "HINT: a confident guess gets the short wait. Equal to the threshold is confident."


def test_threshold_gives_the_share():
    assert threshold_for_share([0.2, 0.9, 0.4, 0.7], 0.5) == 0.7, "HINT: see the example in the docstring."
    p = np.random.default_rng(0).random(1001)
    t = threshold_for_share(p, 0.6)
    assert np.mean(p >= t) >= 0.6 > np.mean(p > t), "HINT: the highest threshold that still reaches the share."


@pytest.mark.parametrize("statistic, delay", [("median", 100), ("mean", 540), ("p95", 1200)])
def test_matching_depends_on_the_statistic(statistic, delay):
    t_eot = [292] * 60 + [1392] * 40
    assert matched_fixed_delay(t_eot, statistic, VadParams()) == pytest.approx(delay), \
        "HINT: a fixed policy's t_eot is stop debounce + delay for every turn."


def test_matched_delay_is_never_negative():
    assert matched_fixed_delay([100], "mean", VadParams()) == 0, "HINT: no policy can fire before the VAD stop."
