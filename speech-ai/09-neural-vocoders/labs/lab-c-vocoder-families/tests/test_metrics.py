"""Paired metrics."""
from dataclasses import replace

import numpy as np
import pytest

from contract import HIFIGAN_V1, VOCOS
from metrics import log_f0_rmse, mel_l1, paired_interval, voicing_error

X = np.random.default_rng(0).standard_normal(9000) * 0.05


def test_mel_l1_uses_the_given_ruler():
    assert mel_l1(X, X, HIFIGAN_V1) == 0
    assert mel_l1(X, np.e * X, HIFIGAN_V1) == pytest.approx(1), "HINT: a gain of e is one nat in every cell."
    assert mel_l1(X, np.e * X, replace(HIFIGAN_V1, power=2.0)) == pytest.approx(2), "HINT: use the contract argument."
    assert mel_l1(X, np.e * X[:7000], VOCOS) == pytest.approx(1, abs=0.1), "HINT: compare the frames both signals have."


def test_f0_error_ignores_unvoiced_frames():
    ref, out = np.array([100.0, 0, 200, 150]), np.array([200.0, 90, 200, 0])
    assert log_f0_rmse(ref, out) == pytest.approx(np.log(2) / np.sqrt(2)), "HINT: two frames are voiced in both."
    assert voicing_error(ref, out) == 0.5, "HINT: a false voice and a lost voice are both errors."
    assert np.isnan(log_f0_rmse(ref, np.zeros(4))), "HINT: with no common voiced frame there is no pitch error."


def test_interval_is_paired():
    speakers = np.repeat(np.arange(8), 3)
    a = np.random.default_rng(1).uniform(0, 10, 24)
    mean, low, high = paired_interval(a, a + 0.5, speakers)
    assert (mean, low, high) == pytest.approx((0.5, 0.5, 0.5)), "HINT: the spread between clips must cancel."


def test_interval_resamples_speakers():
    speakers = np.repeat(np.arange(6), 40)
    d = np.repeat([1.0, -1, 1, -1, 1, -1], 40)
    _, low, high = paired_interval(np.zeros(240), d, speakers)
    assert high - low > 1.0, "HINT: 40 clips of one speaker are not 40 samples."


def test_interval_weighs_clips_not_speakers():
    mean, _, _ = paired_interval([0, 0, 0, 0], [1, 1, 1, 5], ["a", "a", "a", "b"])
    assert mean == pytest.approx(2.0), "HINT: the estimate is the mean over clips."
