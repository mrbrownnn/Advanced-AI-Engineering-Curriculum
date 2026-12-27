import math

import numpy as np
import pytest
import torch

from ctc_model import TinyEncoder
from frames import (attention_score_bytes, conversion_error, encoder_frames, frame_seconds, frames_needed,
                    is_feasible, max_token_rate, paired_wer_difference, perturbed_frames)
from toy_speech import DIM


def test_lesson_frame_rates():
    assert math.isclose(frame_seconds(0.01, 4), 0.04) and math.isclose(frame_seconds(0.01, 8), 0.08), \
        "HINT: hop times subsampling."
    assert encoder_frames(3000, 8) == 375 and encoder_frames(1000, 4) == 250, "HINT: Lesson 5.3, 30 s and 10 s."


def test_encoder_frames_match_a_real_stack_of_strided_convolutions():
    for k in (4, 8):
        model = TinyEncoder(3, k)
        for n in (37, 40, 41, 47, 48):
            got = model(torch.zeros(1, n, DIM)).shape[1]
            assert encoder_frames(n, k) == got, f"HINT: {n} feature frames at {k}x give {got} encoder frames."


def test_lesson_feasibility_cases():
    fast = list(range(1, 30)) + [29]                     # 30 characters, one repeat
    assert frames_needed(fast) == 31, "HINT: 15 chars/s for 2 s plus one repeat."
    assert not is_feasible(200, fast, 8) and is_feasible(200, fast, 4), "HINT: 25 frames at 80 ms, 50 at 40 ms."
    clip = list(range(70)) + [69, 69]                    # 72 tokens, two repeats
    assert frames_needed(clip) == 74 and is_feasible(400, clip, 4) and not is_feasible(400, clip, 8), \
        "HINT: guided practice (a) of Lesson 5.3."


def test_the_bound_is_not_strict():
    assert is_feasible(80, list(range(10)), 8) and not is_feasible(80, list(range(11)), 8), \
        "HINT: T = U + r still has exactly one path."


@pytest.mark.parametrize("tokens,n,k", [([1, 1, 2], 32, 8), ([1, 1, 2], 24, 8), ([1, 2, 2, 2], 21, 4), ([1, 2, 2, 2], 24, 4)])
def test_feasibility_agrees_with_the_library_loss(tokens, n, k):
    t = encoder_frames(n, k)
    lp = torch.zeros(t, 1, 4).log_softmax(-1)
    loss = torch.nn.functional.ctc_loss(lp, torch.tensor([tokens]), torch.tensor([t]), torch.tensor([len(tokens)]))
    assert is_feasible(n, tokens, k) == bool(torch.isfinite(loss)), \
        f"HINT: {tokens} in {t} encoder frames: the library says {float(loss)}."


def test_speed_perturbation_shortens_audio_only():
    assert perturbed_frames(1300, 1.3) == 1000 and perturbed_frames(100, 0.5) == 200, "HINT: divide by the speed."


def test_attention_cost():
    a, b = (attention_score_bytes(2, 8, t) for t in (250, 125))
    assert b == 2 * 8 * 125 * 125 * 4 and a == 4 * b, "HINT: the score tensor is quadratic in T."


def test_max_token_rate():
    assert math.isclose(max_token_rate(0.01, 8), 12.5) and math.isclose(max_token_rate(0.01, 4, 0.25), 20.0), \
        "HINT: 25 encoder frames per second; a quarter more frames than tokens."


def test_wrong_hop_gives_a_drift_not_an_offset():
    assert conversion_error(0, 0.0125, 0.01, 8) == 0, "HINT: frame 0 starts at 0 under every hop."
    assert math.isclose(conversion_error(600, 0.0125, 0.01, 8), -12.0), \
        "HINT: frame 600 starts at 60 s, and the code reports 48 s. Sign: reported minus true."


def test_paired_difference():
    rng = np.random.default_rng(0)
    hard = rng.integers(0, 9, 200)                       # difficulty shared by both systems
    n = np.full(200, 10)
    point, low, high = paired_wer_difference(hard, hard + 1, n)
    assert math.isclose(point, 0.1) and math.isclose(low, 0.1) and math.isclose(high, 0.1), \
        "HINT: b makes exactly one more error everywhere, so nothing varies. Did you resample a and b separately?"
    n = np.array([1] * 100 + [19] * 100)
    e = np.array([1] * 100 + [0] * 100)
    point, low, high = paired_wer_difference(np.zeros(200), e, n)
    assert math.isclose(point, 0.05) and low < 0.05 < high, "HINT: pool errors over pooled reference words."
