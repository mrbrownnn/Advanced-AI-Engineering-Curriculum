"""Worked numbers of Lesson 1.2, and the behaviour that the uniform-error model hides."""
import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from quantize import flatness, noise_floor_dbfs, quantize, sqnr_db, sqnr_formula_db, step
from signals import db, rms, tone


def test_worked_numbers():
    assert step(16) == 2 ** -15, "HINT: 2^N codes cover a range of width 2. q = 2^-N shifts everything by 6 dB."
    assert [round(sqnr_formula_db(n), 2) for n in (8, 16, 24)] == [49.93, 98.09, 146.26], "HINT: 1.76 + 6.02 N."
    assert [round(noise_floor_dbfs(n), 2) for n in (8, 12, 16)] == [-52.94, -77.02, -101.10], "HINT: q / sqrt(12)."
    assert noise_floor_dbfs(16, "tpdf") - noise_floor_dbfs(16) == pytest.approx(4.77, abs=0.005), \
        "HINT: TPDF has the variance of two uniform variables, plus the rounding itself."
    assert noise_floor_dbfs(16, "rpdf") - noise_floor_dbfs(16) == pytest.approx(3.01, abs=0.005), "HINT: RPDF: one more."


@settings(max_examples=60, deadline=None)
@given(st.integers(2, 16), st.floats(-1.5, 1.5))
def test_grid_and_saturation(bits, v):
    y = quantize(np.array([v]), bits)[0]
    q = 2 / 2 ** bits
    assert (y / q) == round(y / q) and -1 <= y <= 1 - q, "HINT: the largest code is one step below full scale."
    if -1 <= v <= 1 - q:
        assert abs(y - v) <= q / 2 + 1e-12, "HINT: round to nearest, do not truncate."


def test_sqnr_of_known_error():
    x = tone(1000, 16000, 1.0)
    assert sqnr_db(x, x + tone(3000, 16000, 1.0, 0.01)) == pytest.approx(40, abs=0.01), "HINT: a power ratio."
    assert sqnr_db(x, x) == float("inf"), "HINT: no error, no finite ratio."


def test_small_signal_vanishes_without_dither():
    x = tone(440, 16000, 1.0, 0.3 * 2 ** -15)
    assert not quantize(x, 16).any(), "HINT: Lesson 1.2: a sine of amplitude 0.3 q never leaves the zero code."
    y = quantize(x, 16, "tpdf", np.random.default_rng(0))
    gain = np.dot(y, x) / np.dot(x, x)
    assert gain == pytest.approx(1, abs=0.1), "HINT: with dither before rounding, the signal survives on average."


@pytest.mark.parametrize("dither", ["rpdf", "tpdf"])
def test_dither_noise_power(dither):
    x = tone(997, 48000, 2.0, 0.25)
    e = quantize(x, 12, dither, np.random.default_rng(1)) - x
    assert db(rms(e)) == pytest.approx(noise_floor_dbfs(12, dither), abs=0.1), \
        "HINT: is each uniform variable one step wide and centred on zero? Is rounding done after the sum?"


def test_only_tpdf_makes_error_power_independent_of_the_signal():
    def spread(dither):
        rng = np.random.default_rng(2)
        q = step(8)
        return np.ptp([np.var(quantize(np.full(40000, c * q), 8, dither, rng) - c * q) / (q * q / 12)
                       for c in (0.0, 0.25, 0.5)])
    assert spread("tpdf") < 0.15, "HINT: the two uniform variables must be independent draws."
    assert spread("rpdf") > 2, "HINT: one uniform variable cannot do this. Is a second one being added?"


def test_flatness():
    noise = np.random.default_rng(3).standard_normal(48000)
    assert flatness(noise) > 0.95, "HINT: average the spectrum over segments first."
    assert flatness(tone(1000, 16000, 3.0) + 1e-3 * noise) < 0.01, "HINT: geometric mean over arithmetic mean."
    assert flatness(noise) == pytest.approx(flatness(100 * noise)), "HINT: flatness has no units."
    spec = np.fft.rfft(noise)
    spec[36000 // 2:] *= 0.01           # the top quarter of the band is 40 dB lower
    assert flatness(np.fft.irfft(spec)) == pytest.approx(0.1 / 0.75, rel=0.1), \
        "HINT: with 3/4 of the bins at 1 and 1/4 at 1e-4, what are the two means?"
