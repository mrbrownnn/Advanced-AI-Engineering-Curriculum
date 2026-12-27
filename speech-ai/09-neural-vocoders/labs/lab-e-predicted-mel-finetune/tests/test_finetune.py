"""Splits, pairing, scores and the decision rule."""
from types import SimpleNamespace as Clip

import numpy as np
import pytest

from contract import HIFIGAN_V1
from finetune import check_pair, choose_steps, decide, implied_mel, spectral_error, split_clips
from melspec import filterbank

CLIPS = [Clip(speaker=s, text=t) for s in "abcd" for t in range(4)]


def test_split_holds_out_both_speaker_and_text():
    parts = split_clips(CLIPS, ["c"], ["d"], [2, 3])
    names = {k: sorted((c.speaker, c.text) for c in v) for k, v in parts.items()}
    assert names["train"] == [("a", 0), ("a", 1), ("b", 0), ("b", 1)], \
        "HINT: a training clip shares neither its speaker nor its text with the held-out sets."
    assert names["validation"] == [("c", 2), ("c", 3)] and names["test"] == [("d", 2), ("d", 3)], \
        "HINT: a held-out speaker reading a training text is not a clean test."


def test_split_rejects_a_shared_speaker():
    with pytest.raises(ValueError):
        split_clips(CLIPS, ["c", "d"], ["d"], [3])


def test_pairing():
    check_pair(861, 220500, 256), check_pair(862, 220500, 256)      # both padding rules of Lesson 9.1
    check_pair(10, 2560 + 256, 256)
    for frames in (858, 865, 930):
        with pytest.raises(ValueError):
            check_pair(frames, 220500, 256)
            pytest.fail(f"{frames} frames accepted. HINT: too long is as wrong as too short.")


def test_spectral_error_is_against_the_recording():
    clip = Clip(mag=np.zeros((3, 4)), mel=np.full((3, 4), 9.0))
    assert spectral_error(np.array([[1.0, -1, 0, 0]] * 3), clip) == pytest.approx(0.5), \
        "HINT: errors of opposite sign do not cancel."


def test_implied_mel():
    bank = filterbank(HIFIGAN_V1)
    mag = np.random.default_rng(0).uniform(0.1, 5, (6, 513))
    got = implied_mel(np.log(mag), bank, 1e-5)
    assert got.shape == (6, 80) and got[2, 7] == pytest.approx(np.log(bank[7] @ mag[2])), \
        "HINT: exp, then the filterbank, then log."
    assert implied_mel(np.full((1, 513), -40.0), bank, 1e-5) == pytest.approx(np.log(1e-5)), "HINT: apply the floor."


def test_choose_steps():
    pred, truth = {0: 1.0, 100: 0.8, 300: 0.7, 900: 0.6}, {0: 0.5, 100: 0.52, 300: 0.55, 900: 0.7}
    assert choose_steps(pred, truth, 0.06) == 300, "HINT: filter by the margin first, then take the best."
    assert choose_steps(pred, truth, 0.0) == 0, "HINT: the base model is always allowed."
    assert choose_steps(pred, truth, 9.0) == 900
    assert choose_steps({0: 1.0, 300: 0.7, 100: 0.7}, {0: 0, 300: 0, 100: 0}, 0.1) == 100, "HINT: ties go to fewer steps."


@pytest.mark.parametrize("gain, regression, want", [
    ((0.10, 0.05, 0.15), (0.01, -0.01, 0.03), "ship"),
    ((0.10, 0.01, 0.19), (0.01, -0.01, 0.03), "inconclusive"),
    ((0.10, 0.05, 0.15), (0.05, 0.03, 0.07), "inconclusive"),
    ((0.10, 0.05, 0.15), (0.09, 0.06, 0.12), "reject"),
    ((0.00, -0.02, 0.01), (0.00, 0.00, 0.00), "reject"),
    ((0.10, 0.01, 0.19), (0.09, 0.06, 0.12), "reject")])
def test_decision(gain, regression, want):
    assert decide(gain, regression, min_gain=0.02, margin=0.05) == want, \
        "HINT: each condition uses the end of the interval that argues against it."
