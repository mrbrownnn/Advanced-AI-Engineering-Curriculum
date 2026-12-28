import math

import numpy as np
import pytest

from geometry import (alias_period, content_box, distortion, glyph_in_patches, kept_box, kept_fraction, scales,
                      to_encoder)
from geometry_ops import apply_policy
from resample import resize

SHOT = (2340, 1080)     # height, width of the phone screenshot in Lesson 1.2


def test_lesson_screenshot():
    assert kept_fraction(*SHOT, "crop") == pytest.approx(0.462, abs=5e-4), "HINT: short side over long side."
    assert kept_fraction(*SHOT, "pad") == kept_fraction(*SHOT, "squash") == 1, "HINT: pad and squash remove nothing."
    assert scales(*SHOT, 336, "crop")[0] == pytest.approx(0.311, abs=5e-4), "HINT: 336 / 1080."
    assert scales(*SHOT, 336, "pad")[0] == pytest.approx(0.1436, abs=5e-5), "HINT: 336 / 2340."
    for policy, patches in (("crop", 0.44), ("pad", 0.21), ("squash", 0.21)):
        assert glyph_in_patches(20, *SHOT, 336, 14, policy) == pytest.approx(patches, abs=5e-3), \
            f"HINT: 20 px glyph under {policy}. A glyph height is scaled by the vertical factor."
    assert distortion(*SHOT, "squash") == pytest.approx(2.17, abs=5e-3) and distortion(*SHOT, "crop") == 1, "HINT: 2340 / 1080."


def test_lesson_photo_and_its_transpose():
    assert kept_fraction(3024, 4032, "crop") == 0.75 == kept_fraction(4032, 3024, "crop"), "HINT: works for wide and tall."
    top, bottom, left, right = content_box(3024, 4032, 336, "pad")
    assert (top, bottom, left, right) == pytest.approx((42, 294, 0, 336)), "HINT: 252 rows of content, centred."
    assert distortion(3024, 4032, "squash") == pytest.approx(4 / 3) == distortion(4032, 3024, "squash"), "HINT: never below 1."
    assert glyph_in_patches(40, 1080, 2340, 336, 14, "squash") == pytest.approx(40 * 336 / 1080 / 14), \
        "HINT: on a WIDE image the vertical squash factor is the larger one."


def test_kept_box():
    assert kept_box(*SHOT, "crop") == pytest.approx((630, 1710, 0, 1080)), "HINT: a 1080 px square in the middle of 2340 rows."
    assert kept_box(1080, 2340, "crop") == pytest.approx((0, 1080, 630, 1710)), "HINT: a wide image loses its sides."
    assert kept_box(*SHOT, "pad") == pytest.approx((0, 2340, 0, 1080)), "HINT: everything reaches the encoder."


def test_unknown_policy():
    with pytest.raises(ValueError):
        scales(10, 10, 5, "stretch")
        pytest.fail("HINT: a typo in a config must not fall back to a default policy.")


@pytest.mark.parametrize("h,w", [(300, 180), (180, 300), (200, 200), (171, 113)])
@pytest.mark.parametrize("policy", ["crop", "pad", "squash"])
def test_a_dot_lands_where_to_encoder_says(h, w, policy):
    for y, x in ((h * .5, w * .5), (h * .4, w * .6), (h * .1, w * .12), (h * .9, w * .85)):
        img = np.zeros((h, w, 3), np.uint8)
        yy, xx = np.mgrid[:h, :w] + 0.5
        img[np.hypot(yy - y, xx - x) < 6] = 255
        out = apply_policy(img, policy, 96, fill=(0, 0, 0))[..., 0].astype(float)
        ey, ex = to_encoder(y, x, h, w, 96, policy)
        if not (6 < ey < 90 and 6 < ex < 90):
            if ey < -6 or ey > 102 or ex < -6 or ex > 102:
                assert out.max() < 20, f"HINT: ({y:.0f}, {x:.0f}) should be cut away under {policy}, but it is visible."
            continue
        gy, gx = np.mgrid[:96, :96] + 0.5
        got = (out * gy).sum() / out.sum(), (out * gx).sum() / out.sum()
        assert got == pytest.approx((ey, ex), abs=0.75), f"HINT: {h} x {w}, {policy}: the dot is at {got}, you said {(ey, ex)}."


@pytest.mark.parametrize("period,factor", [(7, 6), (5, 6), (6.5, 6), (13, 6), (2.5, 4)])
def test_alias_period_predicts_an_unfiltered_resize(period, factor):
    n = 240
    x = np.arange(n * factor) + 0.5
    wave = np.round(127 + 100 * np.cos(2 * np.pi * x / period)).astype(np.uint8)
    img = np.repeat(np.repeat(wave[None, :, None], 8, 0), 3, 2)
    row = resize(img, 8, n, "noaa")[4, :, 0].astype(float)
    spectrum = np.abs(np.fft.rfft(row - row.mean(), 16 * n))
    measured = 16 * n / spectrum.argmax()
    assert alias_period(period, factor) == pytest.approx(measured, rel=0.03), \
        f"HINT: stripes of {period} px at {factor}x show up with a period of {measured:.1f} output px."


def test_stripes_can_vanish_or_survive():
    assert math.isinf(alias_period(3, 6)), "HINT: exactly two cycles per output pixel: every sample is the same."
    assert alias_period(24, 6) == pytest.approx(4), "HINT: slow stripes are not aliased, only scaled."
