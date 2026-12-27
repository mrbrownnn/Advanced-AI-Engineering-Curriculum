"""Energy, window construction, grid mapping, and the metrics."""
import numpy as np
import pytest

from vad import energy_db, energy_scores, make_windows, to_frames
from vad_metrics import all_speech_f1, detection_error_rate, f1, roc_auc


def test_energy_is_dbfs():
    assert energy_db(np.full(1000, 0.1), 400, 160) == pytest.approx([-20] * 4), "HINT: RMS 0.1 is -20 dBFS. Four complete frames fit."
    assert energy_db(np.full(400, -0.01), 400, 160) == pytest.approx([-40], abs=1e-3), "HINT: squares have no sign."
    assert np.isfinite(energy_db(np.zeros(400), 400, 160)).all() and len(energy_db(np.zeros(10), 400, 160)) == 0


def test_zero_db_snr_sits_three_db_up():
    rng = np.random.default_rng(0)
    noise, speech = rng.standard_normal((2, 160000)) * 0.05
    gap = energy_db(noise + speech, 512, 512).mean() - energy_db(noise, 512, 512).mean()
    assert gap == pytest.approx(3.01, abs=0.15), "HINT: equal powers add, so the frame power doubles."
    scores = energy_scores(energy_db(np.concatenate([noise, noise + speech]), 512, 512))
    assert (scores > 6).mean() < 0.01, "HINT: a 6 dB margin over the floor must miss these frames (Lesson 7.1, step 3)."


def test_windows():
    x = np.arange(1, 1601.0)
    native, padded, re = (make_windows(x, 320, m) for m in ("native", "padded", "rechunked"))
    assert native.shape == (3, 512) and padded.shape == re.shape == (5, 512), "HINT: whole frames only."
    assert np.array_equal(native.ravel(), x[:1536]), "HINT: native windows cover the audio once, in order."
    for i in range(5):
        assert np.array_equal(padded[i, :320], x[i * 320:(i + 1) * 320]) and not padded[i, 320:].any(), "HINT: zeros go after the samples."
        assert re[i, -1] == (i + 1) * 320, "HINT: window i ends where frame i ends."
        if i:
            assert np.array_equal(re[i], x[(i + 1) * 320 - 512:(i + 1) * 320]), "HINT: the older samples come from the audio."
    assert not re[0, :192].any(), "HINT: nothing exists before the audio starts."
    for bad in (("padded", 600), ("other", 320)):
        with pytest.raises(ValueError):
            make_windows(x, bad[1], bad[0])


def test_grid_mapping():
    probs = np.array([0.0, 1.0, 2.0])
    assert list(to_frames(probs, 512, 320, 6)) == [0, 0, 1, 2, 2, 2], \
        "HINT: centres are 160, 480, 800, 1120, 1440, 1760. The last lies past the last window."
    assert list(to_frames(probs, 512, 512, 3)) == [0, 1, 2]


def test_auc_by_definition():
    rng = np.random.default_rng(1)
    y, s = rng.random(60) < 0.4, rng.integers(0, 6, 60).astype(float)
    want = np.mean([(a > b) + 0.5 * (a == b) for a in s[y] for b in s[~y]])
    assert roc_auc(y, s) == pytest.approx(want), "HINT: ties count one half."
    assert roc_auc(y, 3 * s - 7) == pytest.approx(want) and roc_auc(y, -s) == pytest.approx(1 - want)
    with pytest.raises(ValueError):
        roc_auc([True, True], [0.1, 0.2])


def test_all_speech_baseline():
    assert all_speech_f1(0.25) == pytest.approx(0.40) and all_speech_f1(0.745) == pytest.approx(0.854, abs=1e-3)
    y = np.arange(100) < 30
    assert f1(y, np.ones(100, bool)) == pytest.approx(all_speech_f1(0.3)), "HINT: precision equals the prior."
    assert f1(y, np.zeros(100, bool)) == 0.0


def test_detection_error_rate():
    mask = np.zeros(1000, bool)
    mask[200:600] = True
    assert detection_error_rate(mask, [(100, 300), (400, 600)]) == pytest.approx((100 + 100) / 400), \
        "HINT: the denominator is reference speech, not the file length."
    assert detection_error_rate(mask, [(200, 600), (900, 5000)]) == pytest.approx(100 / 400), "HINT: score inside the file only."
    assert detection_error_rate(mask, []) == 1.0
    with pytest.raises(ValueError):
        detection_error_rate(np.zeros(5, bool), [])
