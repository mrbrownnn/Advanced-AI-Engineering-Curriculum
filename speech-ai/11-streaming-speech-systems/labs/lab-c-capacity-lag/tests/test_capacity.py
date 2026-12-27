import numpy as np
import pytest

from capacity import (diagnose, fit_slope, max_streams, predicted_slope, reprocessed_audio, service_growth,
                      stream_rtf)
from load import Done, Job


def test_worked_examples():
    for chunk, streams in [(1.0, 4), (0.5, 2), (0.25, 1)]:
        rtf = stream_rtf(0.12, 0.08, chunk)
        assert rtf == pytest.approx(0.2 / chunk), "HINT: an update comes every C seconds."
        assert max_streams(rtf) == streams, "HINT: floating point can turn 4 into 3.9999."
    assert max_streams(0.1, u_max=0.3) == 3, "HINT: 0.3 / 0.1 is 2.9999999999999996 in Python."
    assert max_streams(0.104) == 7 and max_streams(0.9) == 0, "HINT: round down, even to zero."
    assert stream_rtf(0.12, 0.08, 1.0, 0.5) == pytest.approx(0.1), "HINT: gated updates cost nothing."
    assert reprocessed_audio(1.0, 30) == 465 and reprocessed_audio(0.5, 4) == 5.0, "HINT: an arithmetic series."


def test_predicted_slope():
    assert predicted_slope(1.032) == pytest.approx(0.032) and predicted_slope(0.7) == 0, \
        "HINT: an idle device does not bring lag below zero."


def test_fit_slope():
    t = np.linspace(100, 1300, 50)
    assert fit_slope(t, 2 + 0.0317 * t) == pytest.approx(0.0317), "HINT: the intercept must not matter."
    y = 1.0 + 0.1 * t
    y[-1] += 50
    assert fit_slope(t, y) != pytest.approx((y[-1] - y[0]) / (t[-1] - t[0])), "HINT: use all points, not two."


def run(service, lag):
    """400 updates with given service(t) and lag(t)."""
    return [Done(Job(0, float(t), service(t), 0.0), 0.0, t + lag(t), 1) for t in range(400)]


def test_service_growth_ignores_queueing():
    assert service_growth(run(lambda t: 0.2, lambda t: 0.1 * t)) == pytest.approx(1.0), "HINT: lag is not service time."
    assert service_growth(run(lambda t: 0.1 if t < 100 else 0.3 if t >= 300 else 9.0, lambda t: 0.3)) \
        == pytest.approx(3.0), "HINT: first quarter and last quarter only."


def test_diagnose():
    flat, rising = run(lambda t: 0.2, lambda t: 0.2), run(lambda t: 0.2, lambda t: 0.2 + 0.05 * t)
    grows = run(lambda t: 0.2 + 0.001 * t, lambda t: 0.3)
    assert diagnose(flat, flat) == "healthy"
    assert diagnose(flat, rising) == "saturation"
    assert diagnose(grows, rising) == "leak", "HINT: a leak raises lag under load too, so test the lone stream first."
    assert diagnose(grows, flat) == "leak", "HINT: it will hurt later, even if the lag is still flat."
