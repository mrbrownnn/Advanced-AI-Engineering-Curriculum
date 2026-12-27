"""The instruments. A wrong instrument makes every later table wrong."""
import math

import numpy as np
import pytest

from measure import edge_hz, max_abs_diff, tone_level_db
from signals import tone


@pytest.mark.parametrize("amp", [1.0, 0.5, 1e-4])
@pytest.mark.parametrize("phase", [0.0, 1.1])
def test_level_of_a_tone(amp, phase):
    y = tone(1234.5, 16000, 0.2, amp, phase)
    assert tone_level_db(y, 1234.5, 16000) == pytest.approx(20 * math.log10(amp), abs=0.02), \
        "HINT: amplitude 1 must read 0 dB for any phase."


def test_level_ignores_other_tones():
    y = tone(1000, 16000, 0.2) + tone(3000, 16000, 0.2, 0.001)
    assert tone_level_db(y, 3000, 16000) == pytest.approx(-60, abs=0.2), "HINT: without a window, leakage hides it."
    assert tone_level_db(np.zeros(1000), 3000, 16000) == pytest.approx(-200), "HINT: apply the floor."


def test_edge():
    f = [1000, 2000, 3000, 4000, 5000]
    assert edge_hz(f, [-1, -1, -5, -9, -20]) == pytest.approx(3500), "HINT: relative to the first level, interpolated."
    assert edge_hz(f, [0, -12, -3, -12, -20]) == pytest.approx(1500), "HINT: the first crossing counts."
    assert edge_hz(f, [0, -5, -10, -20, -30], 10) == pytest.approx(3000), "HINT: use drop_db."
    assert math.isnan(edge_hz(f, [0, 0, -1, -1, -2])), "HINT: no crossing, no edge."


def test_diff():
    a, b = np.zeros(10), np.zeros(10)
    b[0], b[4] = 5, -2
    assert max_abs_diff(a, b) == 5 and max_abs_diff(a, b, skip=1) == 2, "HINT: absolute value, then drop both ends."
    with pytest.raises(ValueError):
        max_abs_diff(np.zeros(4), np.zeros(1))
