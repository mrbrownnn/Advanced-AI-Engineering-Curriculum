import numpy as np
import pytest

from estimate import Tracker, kalman_update


def test_worked_examples():
    assert kalman_update(1.0, 0.04, 1.2, 0.01) == pytest.approx((1.16, 0.008)), \
        "HINT: the gain is the prior's share of the total variance."
    assert kalman_update(1.0, 0.04, 1.2, 0.16) == pytest.approx((1.04, 0.032)), \
        "HINT: a worse sensor must move the estimate less."


def test_order_of_fusion_does_not_matter():
    a = kalman_update(*kalman_update(0.0, 1.0, 0.3, 0.2), 0.5, 0.1)
    b = kalman_update(*kalman_update(0.0, 1.0, 0.5, 0.1), 0.3, 0.2)
    assert a == pytest.approx(b), "HINT: with no motion between them, two measurements commute."


def test_a_missing_frame_raises_uncertainty_and_trust_in_the_next_one():
    regular = Tracker(0.0, 1e-5, q=0.002, r=2.5e-5, t_obs=0.0)
    gap = Tracker(0.0, 1e-5, q=0.002, r=2.5e-5, t_obs=0.0)
    regular.step(0.01, 0.01)
    gap.step(0.01, 0.10)
    assert gap.x > regular.x, "HINT: after a long gap the prior is weak. Did var grow with elapsed time?"
    assert gap.var > regular.var
    assert gap.t_obs == 0.10, "HINT: the stamp is the capture time of the newest measurement."


def test_filter_beats_the_raw_sensor_and_knows_how_good_it_is():
    rng = np.random.default_rng(0)
    q, r, truth = 0.002, 0.005 ** 2, 0.0
    f, raw, est, var = Tracker(0.0, 1.0, q, r, 0.0), [], [], []
    for k in range(1, 4000):
        truth += rng.normal(0, (q * 0.01) ** 0.5)
        z = truth + rng.normal(0, r ** 0.5)
        f.step(z, k * 0.01)
        raw.append((z - truth) ** 2), est.append((f.x - truth) ** 2), var.append(f.var)
    assert np.mean(est) < 0.75 * np.mean(raw), "HINT: the filter should be better than using z directly."
    assert np.mean(est) == pytest.approx(np.mean(var), rel=0.1), \
        "HINT: the reported variance must match the real squared error."
