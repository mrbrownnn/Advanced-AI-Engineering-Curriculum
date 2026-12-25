import numpy as np
import pytest

import holdout
from world import CONFIRM_IDS, VAL_IDS, Candidate, PromptWorld


def make(looks=1, n=600):
    return holdout.Holdout(CONFIRM_IDS[:n], VAL_IDS, max_looks=looks)


def test_overlap_and_duplicates_are_refused():
    with pytest.raises(ValueError):
        holdout.Holdout(range(2900, 3100), VAL_IDS)
    with pytest.raises(ValueError):
        holdout.Holdout([3000, 3000], VAL_IDS)
    with pytest.raises(ValueError):
        holdout.Holdout([], VAL_IDS)


def test_budget_is_spent_and_nothing_is_read_afterwards():
    w = PromptWorld(seed=1)
    calls = []
    real = w.evaluate
    w.evaluate = lambda *a, **k: (calls.append(1), real(*a, **k))[1]
    h = make(looks=2)
    c = Candidate(7, 0.8)
    h.confirm(w, c, w.carried)
    h.confirm(w, c, w.carried, population="shifted")
    before = len(calls)
    with pytest.raises(holdout.HoldoutExhausted):
        h.confirm(w, c, w.carried)
    assert len(calls) == before, "HINT: an exhausted holdout must not be evaluated at all."
    assert [r["look"] for r in h.history] == [1, 2]
    assert [r["population"] for r in h.history] == ["same", "shifted"]


def test_paired_record():
    w = PromptWorld(seed=3, error_rate=0.02)
    c = Candidate(9, 0.82, style=1.0)
    r = make().confirm(w, c, w.carried)
    assert r["diff"] == pytest.approx((r["improvements"] - r["regressions"]) / 600)
    assert r["diff"] == pytest.approx(r["score"] - r["carried_score"])
    assert r["lower"] < r["diff"] < r["upper"]
    new = w.evaluate(c, CONFIRM_IDS[:600])
    old = w.evaluate(w.carried, CONFIRM_IDS[:600])
    d = np.array([(a or 0) - (b or 0) for a, b in zip(new, old)])
    half = 1.964 * d.std(ddof=1) / np.sqrt(600)
    assert r["upper"] - r["lower"] == pytest.approx(2 * half, rel=0.01), \
        "HINT: interval of the per-item difference, not of two separate scores."


def test_confirmation_uses_the_named_population_and_grader():
    w = PromptWorld(seed=3)
    c = Candidate(9, 0.82, keyword=True, style=1.0)
    same = make().confirm(w, c, w.carried)
    shifted = make().confirm(w, c, w.carried, population="shifted")
    gamed = make().confirm(w, c, w.carried, metric="keyword")
    assert shifted["score"] < same["score"] - 0.03, "HINT: pass the population through."
    assert gamed["score"] > same["score"] + 0.05, "HINT: pass the grader through."
