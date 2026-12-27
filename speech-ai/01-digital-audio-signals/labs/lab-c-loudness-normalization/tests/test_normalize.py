"""The level step: it reaches the target or it says why not."""
import numpy as np
import pytest

from loudness import integrated_lufs, true_peak_dbtp
from normalize import emilia_style, limit, normalize
from signals import tone, utterance

FS = 16000


def clip(level=-26.0, seed=0):
    return utterance(np.random.default_rng(seed), FS, level_db=level)[0]


def peaky():
    x = clip(-30)
    x[8000:8003] += [0.3, 0.5, 0.3]             # a click: sample peak near -6 dBFS
    return x


def test_plain_gain_reaches_target():
    y, r = normalize(clip(-40), FS, -30)
    assert r.action == "gain" and r.output_lufs == pytest.approx(-30, abs=0.05), "HINT: gain = target - measured."
    assert r.requested_db == r.applied_db, "HINT: nothing stopped the requested gain."
    assert np.allclose(y, clip(-40) * 10 ** (r.applied_db / 20)), "HINT: amplitude factor 10^(dB/20)."
    again, r2 = normalize(y, FS, -30)
    assert r2.action == "none" and np.array_equal(again, y) and again is not y, "HINT: a second pass changes nothing."


def test_capped_gain_keeps_the_ceiling():
    x = peaky()
    y, r = normalize(x, FS, -14)
    assert r.action == "capped" and true_peak_dbtp(y) == pytest.approx(-1, abs=0.01), \
        "HINT: Lesson 1.5: a -6 dBFS peak leaves +5 dB under a -1 dBTP ceiling."
    assert r.applied_db < r.requested_db and r.output_lufs < -14, "HINT: the report must show the missed target."
    assert r.would_clip == np.sum(np.abs(x) * 10 ** (r.requested_db / 20) >= 1) > 0, "HINT: count at the requested gain."
    assert r.output_lufs == pytest.approx(integrated_lufs(y, FS)), "HINT: measure the output, do not predict it."


def test_cap_can_turn_a_hot_clip_down():
    x = clip(-26) / np.abs(clip(-26)).max()
    _, r = normalize(x, FS, integrated_lufs(x, FS))
    assert r.action == "capped" and r.applied_db < 0, "HINT: the ceiling also applies when the requested gain is 0."


def test_ceiling_is_the_one_that_was_asked_for():
    x = clip(-40)
    room = -true_peak_dbtp(x)                   # gain that would bring the true peak to 0 dBTP
    target = integrated_lufs(x, FS) + room - 0.5
    assert normalize(x, FS, target)[1].action == "capped", "HINT: -0.5 dBTP does not clip, but it breaks the ceiling."
    assert normalize(x, FS, target, ceiling_dbtp=0.0)[1].action == "gain", "HINT: use ceiling_dbtp."


def test_limiter_reaches_target_within_the_ceiling():
    x = peaky()
    y, r = normalize(x, FS, -20, limiter=True)
    assert r.action == "limited" and true_peak_dbtp(y) <= -1 + 1e-6, "HINT: check the true peak after limiting."
    assert r.output_lufs == pytest.approx(-20, abs=0.5), "HINT: three loud samples must not lower the whole clip."
    assert np.allclose(y[:4000] / x[:4000], y[100] / x[100]), "HINT: far from the peak the gain is constant."


def test_limit_contract():
    x = tone(200, FS, 1.0, 0.5)
    x[8000:8400] *= 4
    y = limit(x, FS, 0.5)
    assert np.abs(y).max() <= 0.5 + 1e-9, "HINT: take the minimum before the average, with the same window."
    g = y[np.abs(x) > 1e-3] / x[np.abs(x) > 1e-3]
    assert g.max() <= 1 + 1e-12 and np.abs(np.diff(g)).max() < 0.05, "HINT: a jump in the gain is a click."
    quiet = tone(200, FS, 1.0, 0.4)
    assert np.allclose(limit(quiet, FS, 0.5), quiet), "HINT: gain is 1 when there is nothing to limit."


def test_silence_is_reported():
    y, r = normalize(np.zeros(FS), FS, -23)
    assert r.action == "unmeasurable" and r.applied_db == 0 and not y.any(), "HINT: -23 - (-inf) is not a gain."


def test_emilia_style_forgets_the_level():
    x = clip(-32)
    a, b = emilia_style(x), emilia_style(x * 10 ** (9 / 20))
    assert np.allclose(a, b, atol=1e-9) and np.abs(a).max() == 1, "HINT: Lesson 1.5, peak-division invariance."
    hot = x.copy()
    hot[8000] = 0.95                            # +3 dB pushes this sample past full scale
    want = hot[100] * 10 ** (3 / 20) / (1 - 2 ** -15)
    assert emilia_style(hot)[100] == pytest.approx(want), "HINT: clamp the gain to +3 dB, saturate, then divide."
    assert not np.allclose(emilia_style(hot), emilia_style(hot * 0.5)), \
        "HINT: saturation is the one thing that makes the two copies differ."
