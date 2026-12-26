import numpy as np
import pytest

import optimizer
import toy
from world import VAL_IDS, PromptWorld


def test_lesson_expected_max():
    got = [toy.expected_max_normal(k) for k in (2, 5, 10, 20)]
    assert got == pytest.approx([0.564, 1.163, 1.539, 1.867], abs=1e-3), "HINT: Lesson 17.4."
    assert toy.expected_max_normal(1) == pytest.approx(0.0, abs=1e-6)
    assert toy.toy_bias(0.8, 200, 20) == pytest.approx(0.0528, abs=1e-4)
    assert toy.toy_bias(0.75, 400, 30) == pytest.approx(0.0442, abs=2e-4)


def test_correlation_shrinks_the_maximum():
    rng = np.random.default_rng(1)
    assert toy.mean_max_equicorrelated(20, 0.5, 200_000, rng) == pytest.approx(1.32, abs=0.02)
    assert toy.mean_max_equicorrelated(20, 1.0, 100_000, rng) == pytest.approx(0.0, abs=0.02), \
        "HINT: with identical errors there is nothing to pick from."


def test_unequal_candidates_split_the_gain():
    r = toy.binomial_selection([0.80] * 19 + [0.83], 200, 0.80, 200_000, np.random.default_rng(2))
    assert r["pick_rate"][-1] == pytest.approx(0.247, abs=0.01), "HINT: how are ties broken?"
    assert r["apparent_gain"] == pytest.approx(0.0548, abs=0.001)
    assert r["real_gain"] == pytest.approx(0.0074, abs=0.0005), \
        "HINT: real gain uses the true quality of the selected candidate."
    assert r["bias"] == pytest.approx(r["apparent_gain"] - r["real_gain"])


def test_call_ledger_worked_example():
    r = optimizer.call_ledger(40, 35, 5, 300, 3)
    assert r == {"minibatch_evals": 1400, "full_evals": 9, "program_evals": 4100,
                 "lm_calls": 12300}, "HINT: which full evaluation happens before trial 1?"


def test_failed_runs_are_scored():
    assert optimizer.score([1, None, 1, 0]) == pytest.approx(0.5), "HINT: Lesson 17.4, failure_score."
    assert optimizer.score([1, None], failure_score=1.0) == 1.0
    with pytest.raises(ValueError):
        optimizer.score([])


class Spy(PromptWorld):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.seen, self.made = [], []

    def propose(self, parent, rng):
        c = super().propose(parent, rng)
        self.made.append(c)
        return c

    def evaluate(self, cand, item_ids, metric="valid", population="same"):
        ids = list(item_ids)
        self.seen.append((cand.id, ids, metric))
        return super().evaluate(cand, ids, metric, population)


def search(adaptive, **kw):
    w = Spy(seed=4, spread=0.04, error_rate=0.05, **kw)
    r = optimizer.run_search(w, VAL_IDS[:100], 12, np.random.default_rng(0),
                             adaptive=adaptive, calls_per_example=2)
    return w, r


def test_search_keeps_a_full_ledger():
    w, r = search(True)
    assert len(r["history"]) == 12 and [h["id"] for h in r["history"]] == [c.id for c in w.made]
    assert r["best_score"] == max(h["score"] for h in r["history"])
    first = next(h for h in r["history"] if h["score"] == r["best_score"])
    assert r["best"].id == first["id"]
    assert r["lm_calls"] == 13 * 100 * 2, "HINT: the carried-over prompt also costs calls."
    assert sum(h["errors"] for h in r["history"]) > 0, "HINT: count the failed executions."
    assert all(ids == list(VAL_IDS[:100]) for _, ids, _ in w.seen), \
        "HINT: every candidate is scored on the same validation items."


def test_adaptive_and_independent_proposals_differ():
    _, a = search(True)
    _, b = search(False)
    assert {h["parent"] for h in b["history"]} == {0}
    assert len({h["parent"] for h in a["history"]}) > 1, "HINT: propose from the best so far."


def test_search_passes_the_metric_through():
    w = Spy(seed=4)
    optimizer.run_search(w, VAL_IDS[:20], 3, np.random.default_rng(0), metric="keyword")
    assert {m for _, _, m in w.seen} == {"keyword"}
