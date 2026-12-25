"""BREAK: starter/bugged_claim_filter.py meets its coverage target and still has a bug.

Measure it: run many calibration draws, log what fit() stored and what apply()
kept, and compare with what the rank argument in Lesson 7.5 predicts. Fix it in
place. This file passes once the bug is gone.
"""
import math
import pathlib
import sys

import pytest

import bugged_claim_filter as bugged

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "fixtures"))
import make_outputs  # noqa: E402

HINT = ("HINT: A guarantee that is met too well costs something. Compare realized coverage with k/(n+1), "
        "and compare every number fit() stores with the calibration data you gave it.")


@pytest.mark.parametrize("alpha,k", [("0.2", 20), ("0.5", 13)])
def test_filter_uses_its_error_budget(alpha, k):
    n, trials = 24, 3000        # k = ceil(25 * (1 - alpha)); scores are not rounded
    pool = [o["claims"] for o in make_outputs.make(trials * (n + 1), "in_dist", 21, digits=None)]
    hits = 0
    for t in range(trials):
        block = pool[t * (n + 1):(t + 1) * (n + 1)]
        f = bugged.ClaimFilter().fit(block[:n], alpha)
        hits += all(ok for _, ok in f.apply(block[n]))
    want = k / 25
    se = math.sqrt(want * (1 - want) / trials)
    got = hits / trials
    assert got > want - 4.5 * se, f"coverage {got:.3f} is below {want}. HINT: Now the guarantee itself is broken. Undo and think again."
    assert got < want + 4.5 * se, f"coverage {got:.3f}, but the rank argument predicts {want}. {HINT}"
