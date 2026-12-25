"""Lab C: late interaction (Lesson 9.5), reranking bounds, padded cost, frontier."""
import json
import pathlib

import numpy as np
import pytest

from rerank import maxsim, pareto, pooled_cosine, rerank, rerank_cost

FIX = json.loads((pathlib.Path(__file__).parents[1] / "fixtures" / "lesson94_95.json").read_text())
Q, D1, D2 = (np.array(FIX[k], float) for k in ("query_tokens", "d1_tokens", "d2_tokens"))
HM = "HINT: for each QUERY token take its best document token, then add over the query tokens."


def test_lesson95_maxsim():
    assert maxsim(Q, D1) == pytest.approx(1.976, abs=1e-3), HM
    assert maxsim(Q, D2) == pytest.approx(1.450, abs=1e-3), HM
    assert maxsim(Q, np.array([[0.0, 1.0], [0.0, 1.0]])) == pytest.approx(1.0), f"Guided practice (a). {HM}"


def test_lesson95_pooled_prefers_the_other_document():
    a, b = pooled_cosine(Q, D1), pooled_cosine(Q, D2)
    assert (a, b) == (pytest.approx(0.9995, abs=1e-4), pytest.approx(0.9997, abs=1e-4)), "HINT: pool, then cosine."
    assert b > a and maxsim(Q, D1) > maxsim(Q, D2), "HINT: pooling averages the per-token evidence away."


def test_empty_sides():
    none = np.zeros((0, 2))
    assert maxsim(Q, none) == maxsim(none, D1) == pooled_cosine(none, D1) == 0.0, "HINT: no tokens, score 0."


def test_rerank_is_bounded_by_its_pool():
    calls = []

    def score(d):
        calls.append(d)
        return {"e": 100, "c": 5, "a": 1, "b": 1, "d": 3}[d]
    assert rerank(list("abcde"), score, 3) == ["c", "a", "b", "d", "e"], \
        "HINT: e is best but sits below the depth; a and b tie and keep their order."
    assert sorted(calls) == ["a", "b", "c"], "HINT: the cost is one call per candidate inside the depth."
    assert rerank(list("abc"), score, 0) == list("abc"), "HINT: depth 0 means no reranking."
    assert rerank(list("abc"), score, 10) == ["c", "a", "b"], "HINT: a pool smaller than the depth is fine."


def test_padded_cost():
    c = rerank_cost([10, 100, 20, 30, 40], batch_size=2, max_len=50)
    assert c == {"batches": 3, "padded_tokens": 200, "real_tokens": 150, "peak_batch_tokens": 100, "truncated": 1}, \
        f"{c}. HINT: rows are (10, 50), (20, 30), (40): 2*50 + 2*30 + 1*40."
    assert rerank_cost([], 8, 50) == {"batches": 0, "padded_tokens": 0, "real_tokens": 0,
                                      "peak_batch_tokens": 0, "truncated": 0}
    assert rerank_cost([50], 8, 50)["truncated"] == 0, "HINT: exactly max_len tokens lose nothing."
    mixed, sorted_ = [10, 90] * 4, sorted([10, 90] * 4)
    assert rerank_cost(mixed, 4, 100)["padded_tokens"] > rerank_cost(sorted_, 4, 100)["padded_tokens"], \
        "HINT: padding is decided per batch."


def test_pareto():
    pts = [{"n": n, "ms": m, "q": q} for n, m, q in
           [("d", 9, 0.70), ("a", 1, 0.5), ("b", 3, 0.7), ("c", 2, 0.4), ("e", 3, 0.6), ("f", 1, 0.5), ("g", 12, 0.8)]]
    got = pareto(pts, "ms", "q")
    assert [(p["ms"], p["q"]) for p in got] == [(1, 0.5), (3, 0.7), (12, 0.8)], \
        "HINT: more cost for equal quality is dominated; so is less quality at the same cost."
    assert len(pts) == 7 and pts[0]["n"] == "d", "HINT: leave the input list alone."
