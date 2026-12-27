"""Counts and costs, checked against the worked numbers of Lessons GM7.1, GM7.2, GM7.4."""
import pytest
from hypothesis import given, settings, strategies as st

from budget import (Contract, Denoiser, call_flops, compression_ratio, crossover_tokens, latent_shape,
                    lost_frames, parallel_seconds, sampling_flops, score_entries, tokens, valid_frames)

C, M = Contract(), Denoiser()
HFRAME = "HINT: the first frame is encoded on its own. Only the frames after it are grouped by ct."
HATT = "HINT: count independent attention problems, then the queries and keys inside each one."
HCOST = "HINT: write the linear and the attention term separately, then count evaluations per step."


def test_worked_example_shapes():
    assert latent_shape(49, 480, 720, C) == (13, 60, 90, 16), HFRAME
    assert tokens(49, 480, 720, C) == (13, 1350, 17550), "HINT: patchify divides each latent side."
    assert compression_ratio(49, 480, 720, C) == pytest.approx(45.23, abs=0.01), \
        "HINT: compare values, not pixels. RGB has 3 per pixel and the latent has its channels."


def test_guided_practice_shapes():
    assert tokens(121, 720, 1280, C) == (31, 3600, 111600), HFRAME
    assert compression_ratio(121, 720, 1280, C) == pytest.approx(46.8, abs=0.05), HFRAME


def test_one_image_is_a_one_frame_clip():
    assert tokens(1, 1024, 1024, C) == (1, 4096, 4096), HFRAME


@pytest.mark.parametrize("bad", [(0, 480, 720), (48, 480, 720), (50, 480, 720), (49, 488, 720), (49, 480, 712)])
def test_requests_that_do_not_fit_are_refused(bad):
    try:
        got = latent_shape(*bad, C)
    except ValueError:
        return
    pytest.fail(f"{bad} was accepted as {got}. HINT: a silent floor loses frames or image edges.")


def test_duration_to_frames():
    got = [valid_frames(6, 8, 4), valid_frames(5, 24, 4), valid_frames(6, 16, 4), valid_frames(0.01, 8, 4)]
    assert got == [49, 121, 97, 1], f"{got}. {HFRAME}"
    assert valid_frames(49, 1, 4) == 49 and valid_frames(50, 1, 4) == 53, "HINT: cover the request; do not cut it."


@settings(max_examples=100, deadline=None)
@given(st.integers(1, 600), st.sampled_from([1, 2, 4, 8]))
def test_frame_rules_agree(frames, ct):
    f = valid_frames(frames, 1, ct)
    assert frames <= f < frames + ct and lost_frames(f, ct) == 0, f"{frames} -> {f}. {HFRAME}"
    kept = 1 + ct * ((frames - 1) // ct)
    assert lost_frames(frames, ct) == frames - kept, \
        "HINT: decode the floored T again. How many frames come back?"


def test_score_entries():
    got = {p: score_entries(13, 1350, p) for p in ("full", "spatial", "temporal", "factored")}
    assert got == {"full": 308002500, "spatial": 23692500, "temporal": 228150, "factored": 23920650}, HATT
    with pytest.raises(ValueError):
        score_entries(2, 2, "diagonal")


@settings(max_examples=50, deadline=None)
@given(st.integers(1, 64), st.integers(1, 5000))
def test_ratio_formula(t, s):
    ratio = score_entries(t, s, "full") / score_entries(t, s, "factored")
    assert ratio == pytest.approx(t * s / (s + t)), HATT


def test_flops_worked_example():
    linear, attention = call_flops(13, 1350, M)
    assert linear == pytest.approx(1.755e14), HCOST
    assert attention == pytest.approx(1.5895885824e14), HCOST
    assert sampling_flops(13, 1350, M, 50, True) / 4e14 == pytest.approx(83.6, abs=0.1), HCOST
    assert sampling_flops(13, 1350, M, 50, True) == 2 * sampling_flops(13, 1350, M, 50, False), HCOST


def test_factored_changes_attention_only():
    full, fact = call_flops(13, 1350, M), call_flops(13, 1350, M, "factored")
    assert fact[0] == full[0] and full[1] / fact[1] == pytest.approx(12.876, abs=0.001), HATT


def test_crossover_balances_the_two_terms():
    n = crossover_tokens(M)
    assert n == pytest.approx(19376, abs=1), "HINT: set the two terms equal and solve for N."
    small = Denoiser(params=2 * 3 * 64 * 500, layers=3, width=64)
    linear, attention = call_flops(1, 500, small)
    assert crossover_tokens(small) == 500 and linear == attention, "HINT: set the two terms equal and solve for N."


def test_parallel_time():
    kw = dict(evaluations=100, layers=42)
    assert parallel_seconds(3.345e16, 4e14, 1, comm_s_per_layer=0.01, **kw) == pytest.approx(83.6, abs=0.1), \
        "HINT: one GPU has nobody to talk to."
    assert parallel_seconds(3.345e16, 4e14, 4, comm_s_per_layer=0.0, **kw) == pytest.approx(20.9, abs=0.1)
    assert parallel_seconds(3.345e16, 4e14, 4, comm_s_per_layer=0.01, **kw) == pytest.approx(62.9, abs=0.1), \
        "HINT: communication is paid per layer and per evaluation. It does not shrink with the GPU count."
