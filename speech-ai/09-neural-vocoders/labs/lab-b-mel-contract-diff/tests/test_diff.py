"""The diff harness and its CI verdict."""
from dataclasses import replace

import numpy as np
import pytest

from contract import BIGVGAN_V2, HIFIGAN_V1, VOCOS
from diff import band_diff, field_diff, verdict

NOISE = np.random.default_rng(0).standard_normal(22050) * 0.1


def test_field_diff_resolves_fmax():
    assert field_diff(HIFIGAN_V1, BIGVGAN_V2) == {"f_max": (8000.0, 11025.0)}, "HINT: None is a value: which one?"
    assert field_diff(BIGVGAN_V2, replace(BIGVGAN_V2, f_max=11025.0)) == {}, \
        "HINT: two spellings of the same frequency are not a mismatch."
    assert set(field_diff(HIFIGAN_V1, VOCOS)) == {"sample_rate", "padding", "n_mels", "f_max", "scale", "norm",
                                                  "log_floor"}


def test_identical_contracts():
    r = band_diff(NOISE, HIFIGAN_V1, HIFIGAN_V1)
    assert r["max_abs"].max() == 0 and r["filterbank_max_abs"] == 0 and verdict(r, 0.0) == "ok"


def test_fmax_mismatch_passes_the_shape_check_only():
    r = band_diff(NOISE, HIFIGAN_V1, BIGVGAN_V2)
    assert r["shape_a"] == r["shape_b"] == (80, 86)
    assert (r["centre_ratio"] > 1.17).sum() == 41, "HINT: ratio is b over a, on band centres."
    assert verdict(r, 0.1) == "values", "HINT: equal shapes are not equal inputs."


def test_norm_mismatch_is_a_pure_offset():
    r = band_diff(NOISE, HIFIGAN_V1, replace(HIFIGAN_V1, norm=None))
    assert r["offset"][[0, 79]] == pytest.approx([3.617, 5.689], abs=2e-3), "HINT: offset is b minus a, signed."
    assert r["residual"].max() < 1e-9, "HINT: subtract each band's own offset first."


def test_different_band_counts_are_not_compared():
    r = band_diff(NOISE, HIFIGAN_V1, VOCOS)
    assert set(r) == {"shape_a", "shape_b", "comparable"} and not r["comparable"], \
        "HINT: band 40 of 80 and band 40 of 100 are different things."
    assert verdict(r, 99.0) == "shape"


def test_one_extra_frame_is_a_shape_failure_and_still_measured():
    r = band_diff(NOISE, HIFIGAN_V1, replace(HIFIGAN_V1, padding="center"))
    assert (r["shape_a"][1], r["shape_b"][1]) == (86, 87) and len(r["mean_abs"]) == 80
    assert verdict(r, 99.0) == "shape", "HINT: one frame per utterance is a contract failure (Lesson 9.1)."


def test_one_bad_band_fails_the_gate():
    r = band_diff(NOISE, HIFIGAN_V1, HIFIGAN_V1)
    r["max_abs"] = np.where(np.arange(80) == 33, 0.5, 0.0)
    assert verdict(r, 0.1) == "values", "HINT: do not average over bands."


def test_fft_size_change():
    r = band_diff(NOISE, HIFIGAN_V1, replace(HIFIGAN_V1, n_fft=2048))
    assert r["filterbank_max_abs"] is None and r["comparable"], "HINT: the matrices have different widths."
