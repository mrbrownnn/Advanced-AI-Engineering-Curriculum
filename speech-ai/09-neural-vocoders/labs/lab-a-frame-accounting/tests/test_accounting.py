"""Worked numbers from Lessons 9.1-9.3, and agreement with real PyTorch operators."""
import pytest
import torch
from hypothesis import given, settings, strategies as st

from accounting import (end_difference, frame_count, istft_length, mu_law_level, receptive_field, side_padding,
                        stack_problems, tconv_length, trace)
from configs import CONFIGS, HIFIGAN_V1, STACK_240, STACK_240_ODD, VOCOS
from measure import fourier_head_length, stft, upsampler_lengths

HPAD = "HINT: count p on both sides, then count complete windows only."
HCONV = "HINT: print the length after every ConvTranspose1d and compare it with your formula for that layer."


def test_ten_seconds_at_22050():
    n = 220_500
    manual = frame_count(n, 1024, 256, side_padding("manual", 1024, 256))
    center = frame_count(n, 1024, 256, side_padding("center", 1024, 256))
    assert (manual, center) == (861, 862), HPAD
    assert (end_difference(n, manual, 256), end_difference(n, center, 256)) == (-84, 172), \
        "HINT: output minus input, with its sign."


def test_padding_rules_reject_what_they_cannot_do():
    with pytest.raises(ValueError):
        side_padding("manual", 1024, 255)
    with pytest.raises(ValueError):
        side_padding("reflect", 1024, 256)


def test_too_short_for_one_window():
    assert frame_count(100, 1024, 256, 384) == 0, "HINT: 868 samples do not hold a 1024-sample window."
    assert frame_count(100, 1024, 64, 0) == 0, "HINT: a count is never negative."
    assert frame_count(256, 1024, 256, 384) == 1, HPAD


@settings(max_examples=30, deadline=None)
@given(st.integers(1024, 9000), st.sampled_from(CONFIGS), st.sampled_from(["manual", "center"]))
def test_frame_count_matches_torch(n, cfg, rule):
    got = frame_count(n, cfg.n_fft, cfg.hop, side_padding(rule, cfg.n_fft, cfg.hop))
    want = stft(torch.zeros(n), cfg, rule).shape[-1]
    assert got == want, f"n={n}, {rule}: you say {got}, torch.stft returns {want}. {HPAD}"


def test_inverse_stft_length_depends_on_the_trim():
    for trim in ("same", "center"):
        for frames in (3, 282):
            got, want = istft_length(frames, 256, trim), fourier_head_length(VOCOS, frames, trim)
            assert got == want, f"trim={trim}, {frames} frames: {got} against {want}. " \
                                "HINT: subtract what is cut from the untrimmed overlap-add length."


def test_length_trace_of_the_pinned_stacks():
    assert trace((8, 8, 2, 2), (16, 16, 4, 4), 100) == [100, 800, 6400, 12800, 25600], HCONV
    assert trace((4, 4, 2, 2, 2, 2), (8, 8, 4, 4, 4, 4), 37) == [37, 148, 592, 1184, 2368, 4736, 9472], HCONV


@settings(max_examples=40, deadline=None)
@given(st.integers(1, 12), st.integers(0, 12), st.integers(1, 40))
def test_transposed_convolution_matches_torch_for_any_kernel(rate, extra, length):
    kernel = rate + extra
    want = upsampler_lengths([rate], [kernel], length)[-1]
    got = tconv_length(length, rate, kernel)
    assert got == want, f"rate {rate}, kernel {kernel}, length {length}: {got} against {want}. {HCONV}"


def test_explicit_padding_is_used():
    assert tconv_length(100, 8, 16, pad=0) == 808, "HINT: pad is on each side; 0 is a value, not a missing one."


def test_stack_problems():
    assert stack_problems(HIFIGAN_V1.rates, HIFIGAN_V1.kernels, 256) == []
    assert stack_problems((8, 8, 4), (16, 16, 8), 256) == [], "HINT: HiFi-GAN V3 is a legal stack."
    assert [p.split()[0] for p in stack_problems(STACK_240.rates, STACK_240.kernels, 256)] == ["product"]
    both = stack_problems(STACK_240_ODD.rates, STACK_240_ODD.kernels, 256)
    assert len(both) == 2 and both[0].startswith("product") and both[1].startswith("layer 0"), \
        "HINT: report the odd kernel - rate too."
    assert stack_problems((8, 8, 2, 2), (16, 16, 4, 3), 256)[0].startswith("layer 3"), \
        "HINT: the product is right here and the length is still wrong."
    assert stack_problems((8, 8, 2, 2), (16, 4, 4, 4), 256), "HINT: a kernel shorter than its stride leaves holes."


def test_receptive_field():
    assert [receptive_field(b) for b in (1, 2, 3, 4, 5)] == [1024, 2047, 3070, 4093, 5116], \
        "HINT: one block must see exactly 1024 samples."
    assert receptive_field(2, (1, 2, 4), kernel=3) == 29, "HINT: a kernel of 3 adds two dilated steps."


def test_mu_law_levels():
    assert mu_law_level(0.01) == 157 and mu_law_level(-0.5) == 16, "HINT: the natural logs divide; keep the sign."
    assert mu_law_level(1.0) == 255 and mu_law_level(-1.0) == 0, "HINT: the ends of the range map to 0 and 255."
