"""SIM, ASR-WER and ranking swaps against Lesson 12.6. Needs your Lab A harness.py."""
import math

import numpy as np
import pytest

from tts_metrics import (asr_errors, changed_swaps, cosine, number_cleanup, paired_difference, seed_cleanup,
                         sim_scores, verdict)


def test_cosine():
    a = math.radians(30)
    assert cosine([5, 0], [math.cos(a), math.sin(a)]) == pytest.approx(0.866, abs=1e-3), \
        "HINT: divide by both lengths. SIM depends only on the angle."
    assert cosine([1, 2], [-2, -4]) == pytest.approx(-1)
    with pytest.raises(ValueError):
        cosine([0, 0], [1, 2])
        pytest.fail("HINT: silence can give a zero vector. That is not SIM 0.")


def test_sim_pairs_each_output_with_its_own_prompt():
    prompts, outputs = [np.array([1.0, 0]), np.array([0, 2.0])], [np.array([3.0, 0]), np.array([1.0, 1.0])]
    got = sim_scores(lambda x: x, prompts, outputs)
    assert got == pytest.approx([1, math.sqrt(0.5)]), "HINT: one cosine per pair, not a cosine of average embeddings."
    with pytest.raises(ValueError):
        sim_scores(lambda x: x, prompts, outputs[:1])
        pytest.fail("HINT: a missing output must not shorten the test set silently.")


def test_cleanups():
    assert seed_cleanup("It's  Five, $5 -- OK?") == "it's five 5 ok", "HINT: the apostrophe stays, digits stay."
    assert number_cleanup("Pay five dollars.") == "pay 5 dollars", "HINT: clean first, then map number words."


def errors(cleanup, text="Pay five dollars.", heard="Pay, 5 dollars."):
    e, n = asr_errors([text], [heard], cleanup)
    return int(e[0]), int(n[0])


def test_worked_example():
    assert errors(seed_cleanup) == (1, 3), "HINT: with this cleanup the digit is an error: WER 1/3."
    assert errors(number_cleanup) == (0, 3), "HINT: apply the cleanup to both sides."
    assert errors(seed_cleanup, "Yes.", "yes yes yes") == (2, 1), "HINT: the input text is the reference."


def test_paired_difference():
    mean, lo, hi = paired_difference([0, 0, 0, 0, 0], [4, 5, 3, 4, 4])
    assert mean == 4 and (hi - lo) / 2 == pytest.approx(0.878, abs=1e-3), "HINT: Lesson 12.4 example 1."
    a = np.array([1.0, 5.0, 9.0, 2.0])
    assert paired_difference(a, a + 1) == pytest.approx((1, 1, 1)), "HINT: Q minus P, item by item."


def test_verdict():
    assert verdict((0.1, 0.05, 0.15), True) == "Q" and verdict((0.1, 0.05, 0.15), False) == "P", \
        "HINT: the interval is Q minus P, and lower WER is better."
    assert verdict((-0.1, -0.2, -0.05), True) == "P" and verdict((-0.1, -0.2, -0.05), False) == "Q"
    assert verdict((0.1, -0.01, 0.2), True) == "tie", "HINT: the interval contains 0."


def test_changed_swaps():
    v = {("a", "x"): "P", ("a", "y"): "Q", ("b", "x"): "tie", ("b", "y"): "P"}
    assert changed_swaps(v) == [(("a", "x"), ("a", "y")), (("a", "y"), ("b", "y"))], \
        "HINT: change one instrument at a time. P to tie is not a reversal."
    assert changed_swaps({("a", "x"): "P", ("b", "y"): "Q"}) == [], "HINT: these two keys differ in two instruments."
