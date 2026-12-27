import math

import numpy as np
import pytest

from decode import fused_score, greedy, pick_weights, tie_beta

A, B = (-4.0, -6.0, 2), (-3.6, -9.5, 4)              # Lesson 5.2


def test_greedy_returns_the_best_path_not_the_best_labelling():
    lp = np.log([[.6, .4], [.6, .4]])
    assert greedy(lp) == [], "HINT: the best path here is blank, blank, even though 'a' has probability 0.64."
    assert greedy(np.log([[.1, .8, .1], [.8, .1, .1], [.1, .8, .1]])) == [1, 1], "HINT: a blank separates repeats."
    assert greedy(np.log([[.1, .8, .1], [.1, .1, .8]]), blank=2) == [1], "HINT: use the blank argument."


def test_fusion_table():
    for beta, wa, wb in [(0, -7.0, -8.35), (1, -5.0, -4.35)]:
        assert math.isclose(fused_score(*A, 0.5, beta), wa) and math.isclose(fused_score(*B, 0.5, beta), wb), \
            "HINT: reproduce the Lesson 5.2 table. The bonus counts words, not letters."


def test_tie_beta():
    assert math.isclose(tie_beta(A, B, 0.5), 0.675) and math.isclose(tie_beta(B, A, 0.5), 0.675), \
        "HINT: -7 + 2b = -8.35 + 4b."
    with pytest.raises(ValueError):
        tie_beta(A, A, 0.5)


def test_pick_weights():
    grid = {(1.0, 0.0): dict(wer=.2, ins=.10), (0.5, 1.0): dict(wer=.2, ins=.05),
            (0.5, 0.5): dict(wer=.2, ins=.05), (0.0, 0.0): dict(wer=.3, ins=.0)}
    assert pick_weights(grid) == (0.5, 0.5), "HINT: WER first, then insertions, then the smallest key."
