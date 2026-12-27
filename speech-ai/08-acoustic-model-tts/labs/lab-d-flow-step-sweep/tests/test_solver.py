import pathlib
import sys

import numpy as np
import pytest
from hypothesis import given, strategies as st

sys.path.append(str(pathlib.Path(__file__).resolve().parents[1] / "starter"))   # toy_voice.py is provided there
from solver import cfm_pair, compute_seconds, guided, paired_change, sample, schedule, sway
from toy_voice import EPSS_TABLE, STD, Voice


@given(st.floats(-3, 3), st.floats(-3, 3), st.floats(0, 0.99), st.sampled_from([0.0, 1e-4, 0.1]))
def test_target_is_the_path_derivative(x0, x1, t, sigma):
    a, u = cfm_pair(x0, x1, t, sigma)
    b, u2 = cfm_pair(x0, x1, t + 0.01, sigma)
    assert u == u2 and (b - a) / 0.01 == pytest.approx(u, abs=1e-6), "HINT: differentiate x_t by t."
    assert cfm_pair(x0, x1, 0.0, sigma)[0] == pytest.approx(x0), "HINT: t = 0 is pure noise."
    assert cfm_pair(x0, x1, 1.0, sigma)[0] == pytest.approx(sigma * x0 + x1), "HINT: sigma_min of the noise stays."


def test_sway_numbers():
    g = schedule(32, sway_coef=-1.0)
    assert g[0] == 0 and g[-1] == pytest.approx(1), "HINT: the warp keeps both ends."
    assert g[1] == pytest.approx(0.0012, abs=1e-4) and (g[1:] < 0.5).sum() == 21, "HINT: Lesson 8.7, step 2."
    assert np.allclose(sway([0.0, 0.3, 1.0], 0.0), [0.0, 0.3, 1.0]), "HINT: coefficient 0 changes nothing."


def test_schedule_order_and_fallback():
    assert schedule(7, table=EPSS_TABLE) == pytest.approx([0, .0625, .125, .1875, .25, .5, .75, 1]), \
        "HINT: table entries are multiples of 1/32."
    assert schedule(8, table=EPSS_TABLE) == pytest.approx(np.arange(9) / 8), "HINT: no row for 8 steps."
    both = schedule(7, -1.0, EPSS_TABLE)
    assert both == pytest.approx(1 - np.cos(np.pi / 2 * np.array([0, 2, 4, 6, 8, 16, 24, 32]) / 32)), \
        "HINT: the warp is applied on top of the table."
    assert schedule(7, 0.0, EPSS_TABLE)[1] == 0.0625, "HINT: a coefficient of 0 is not None, and it still changes nothing."


def test_guidance_convention():
    assert guided(0.5, 0.2, 2.0) == pytest.approx(1.1), "HINT: 3 * 0.5 - 2 * 0.2."
    assert guided(0.5, 0.2, 0.0) == 0.5, "HINT: strength 0 is the conditional prediction."


class Recorder:
    def __init__(self):
        self.calls = []

    def __call__(self, x, t, conditional=True):
        self.calls.append((round(float(t), 6), conditional))
        return np.full_like(x, 2 * t if conditional else 0.0)


def test_euler_uses_the_start_of_each_step():
    x0 = np.zeros((1, 1))
    x, n = sample(Recorder(), x0, [0, 0.5, 1.0])
    assert x[0, 0] == pytest.approx(0.5), "HINT: velocity 2t gives 0 on step one and 1 on step two, each 0.5 wide."
    assert n == 2 and x0[0, 0] == 0, "HINT: without guidance one prediction per step; leave x0 alone."
    x, _ = sample(Recorder(), x0, [0, 0.8, 1.0])
    assert x[0, 0] == pytest.approx(0.32), "HINT: step widths come from the grid."


def test_guidance_doubles_the_work():
    grid = schedule(32)
    assert sample(Recorder(), np.zeros((1, 1)), grid, 2.0)[1] == 64, "HINT: two predictions in a guided step."
    f = Recorder()
    x, n = sample(f, np.zeros((1, 1)), schedule(2), 2.0, guide_first=False)
    assert n == 3 and (0.0, False) not in f.calls and (0.5, False) in f.calls, \
        "HINT: only the first step skips the unconditional prediction."
    assert x[0, 0] == pytest.approx(1.5), "HINT: the second step is guided with 3 * cond - 2 * uncond."
    assert sample(Recorder(), np.zeros((1, 1)), grid, 1e-6)[1] == 32, "HINT: the pinned code has a threshold."


def test_one_step_lands_between_the_modes():
    """Lesson 8.6: one Euler step gives the average of what is plausible."""
    voice, c, s = Voice(), np.zeros(200, int), np.zeros(200, int)
    x0 = np.random.default_rng(0).normal(size=(200, 12))
    one = sample(voice.field(c, s), x0, schedule(1))[0]
    assert np.allclose(one, voice.modes(c, s).mean(1)), "HINT: from t = 0 a full step ends at the conditional mean."
    many = sample(voice.field(c, s), x0, schedule(64))[0]
    assert voice.off_mode(one, c, s).mean() > 1.4 * voice.off_mode(many, c, s).mean(), \
        "HINT: many small steps commit to one mode."


def test_compute_time():
    assert [round(compute_seconds(r, 30), 2) for r in (0.015, 0.038, 0.074)] == [0.45, 1.14, 2.22]


def test_paired_change_uses_sentences():
    a, b = np.array([1.0, 1, 1, 1, 0]), np.zeros(5)
    m, se = paired_change(a, b, [0, 0, 0, 0, 1])
    assert m == pytest.approx(0.5), "HINT: two sentences with equal weight, not five tokens."
    assert se == pytest.approx(0.5), "HINT: standard deviation with ddof=1 over sqrt(number of sentences)."
    assert paired_change([5.0, 9.0], [4.0, 8.0], [0, 1]) == pytest.approx((1.0, 0.0)), "HINT: subtract pair by pair."
