"""BREAK: starter/bugged_service.py runs and its error gets smaller. It is still wrong.

Measure it, find the cause, and fix it in place.
"""
import numpy as np
import pytest

from bugged_service import CartService

HINT = ("HINT: compare the settled error with Lesson WM3.1. Log the estimate and the residual over time, "
        "and ask what each of them should be once the estimate is right.")


def settle(model_bias, gain, horizon=15, steps=600, noise=0.0):
    service, s, rng = CartService(1.0, horizon, model_bias, gain), 0.0, np.random.default_rng(0)
    path = []
    for _ in range(steps):
        s += service.act(s + noise * rng.standard_normal())
        path.append(s)
    return service, 1 - np.mean(path[-200:])


@pytest.mark.parametrize("model_bias,gain", [(0.02, 0.2), (-0.05, 0.2), (0.02, 0.05), (0.02, 0.8)])
def test_service_reaches_the_goal(model_bias, gain):
    _, err = settle(model_bias, gain)
    assert abs(err) < 0.01, f"bias {model_bias}, gain {gain}: settled error {err:.3f}. {HINT}"


def test_service_reaches_the_goal_with_a_noisy_sensor():
    _, err = settle(0.02, 0.2, noise=0.01)
    assert abs(err) < 0.03, f"settled error {err:.3f}. {HINT}"


def test_service_still_smooths_one_outlier():
    service = CartService(1.0, 15, 0.0, 0.2)
    s = 0.0
    for _ in range(20):
        s += service.act(s)
    before = service.estimate
    service.act(s + 1.0)
    assert abs(service.estimate - before) < 0.25, "HINT: keep the gain. One bad reading must not become the estimate."
