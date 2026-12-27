"""Frame budget, and SpecAugment in the units of the frontend."""
from dataclasses import replace

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from budget import (LB, SM, Policy, apply_masks, attention_ratio, draw_masks, frames, longest_time_mask,
                    masked_fraction, positions, rederive, samples_per_position)


def test_published_budgets():
    hint = "HINT: Lesson 2.7 worked example."
    assert [frames(30, h) for h in (80, 160, 320)] == [6000, 3000, 1500], hint
    assert frames(7.3, 160) == 730, hint
    assert frames(2.01, 160) == 201, "HINT: 2.01 * 16000 is not exact in floating point."
    assert positions(3000, 2) == 1500 and positions(3000, 8) == 375, hint
    assert positions(3, 2) == 2 and positions(8, 8) == 1 and positions(9, 8) == 2, "HINT: round up."
    assert samples_per_position(160, 2) == 320, hint
    assert attention_ratio(6001, 3001) == pytest.approx(4.0, abs=0.01), hint


def test_rederive():
    assert rederive(LB, 160, 80, 160, 128) == replace(LB, F=43), "HINT: keep the share of channels."
    assert rederive(LB, 160, 80, 320, 80) == replace(LB, T=50), "HINT: T * hop is a duration. Keep it."
    assert rederive(LB, 160, 80, 80, 80).T == 200
    assert rederive(SM, 160, 80, 160, 80) == SM


def test_short_utterances_hit_the_other_limit():
    assert longest_time_mask(SM, 300) == 60, "HINT: p bounds the mask as a share of the utterance."
    assert longest_time_mask(SM, 3000) == 70 and longest_time_mask(LB, 40) == 40


@settings(max_examples=80, deadline=None)
@given(st.integers(0, 90), st.integers(0, 200), st.sampled_from([0.1, 0.5, 1.0]), st.integers(1, 100),
       st.integers(1, 400), st.integers(0, 10_000))
def test_masks_stay_inside(F, T, p, n_mels, n_frames, seed):
    policy = Policy(F, 2, T, p, 3)
    masks = draw_masks(policy, n_mels, n_frames, np.random.default_rng(seed))
    assert [m[0] for m in masks] == ["mel"] * 2 + ["time"] * 3, "HINT: m_F mel masks, then m_T time masks."
    for axis, start, width in masks:
        size, widest = (n_mels, F) if axis == "mel" else (n_frames, min(T, p * n_frames))
        assert 0 <= width <= widest and start >= 0 and start + width <= size, \
            f"{axis} mask at {start}, width {width}, size {size}. HINT: check the limits on width and start."


def test_mask_widths_are_uniform_and_reach_the_maximum():
    rng = np.random.default_rng(0)
    w = np.array([draw_masks(Policy(4, 1, 4, 1.0, 1), 80, 300, rng)[i][2] for _ in range(3000) for i in (0, 1)])
    share = np.bincount(w, minlength=5) / len(w)
    assert len(share) == 5 and share == pytest.approx(np.full(5, 0.2), abs=0.03), \
        "HINT: widths 0 and the maximum are both possible, and equally likely."


def test_apply_masks():
    x = np.arange(20.0).reshape(4, 5)
    y = apply_masks(x, [("mel", 1, 2), ("time", 4, 1)], fill=-1.0)
    assert x[1, 0] == 5, "HINT: return a copy."
    assert (y[1:3] == -1).all() and (y[:, 4] == -1).all() and y[0, :4].tolist() == [0, 1, 2, 3]
    y = apply_masks(x, [("mel", 0, 1), ("time", 0, 1)])
    assert y[0, 1] == y[2, 0] == 9.5, "HINT: the mean of the unmasked input, for every mask."
    assert np.array_equal(apply_masks(x, [("mel", 2, 0)]), x)


def test_masked_fraction_counts_overlap_once():
    masks = [("time", 0, 30), ("time", 20, 30), ("mel", 0, 40)]
    assert masked_fraction(masks, "time", 100) == 0.5, "HINT: frames 20-29 are covered twice."
    assert masked_fraction(masks, "mel", 80) == 0.5 and masked_fraction([], "mel", 80) == 0
