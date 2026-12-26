import numpy as np
import pytest
from accounting import feasible, run_cache, semantic_model, summarize, wilson
from traffic import Query


def test_lesson_22_4_policies():
    c, s, cps = semantic_model(0.30, 0.02, 0.93, 0.00002, 0.006)
    assert (c, s, cps) == (pytest.approx(0.00422), pytest.approx(0.92442), pytest.approx(0.004565, abs=1e-6))
    c, s, cps = semantic_model(0.55, 0.15, 0.93, 0.00002, 0.006)
    assert s == pytest.approx(0.853275) and cps == pytest.approx(0.003188, abs=1e-6)
    assert semantic_model(1.0, 1.0, 0.9, 0.1, 1)[2] is None


def test_wilson_interval():
    lo, hi = wilson(9, 10)
    assert (lo, hi) == (pytest.approx(0.596, abs=1e-3), pytest.approx(0.982, abs=1e-3)), "HINT: Wilson score"
    assert wilson(10, 10)[0] < 1 and wilson(0, 0) == (0.0, 1.0)


class Scripted:
    """Returns the scripted entry (or None) for each lookup."""

    def __init__(self, answers):
        self.answers, self.inserted = list(answers), []

    def lookup(self, tenant, vector, now):
        a = self.answers.pop(0)
        return None if a is None else type("E", (), {"answer": a})()

    def insert(self, tenant, vector, answer, now):
        self.inserted.append(answer)


def q(answer, ok=True):
    return Query(1.0, "t", answer // 1000, np.ones(1), answer, ok, False)


def test_hit_classification_and_summary():
    cache = Scripted([None, 3001, 3000, 4000, 3001, None])
    rows = run_cache(cache, [q(3001), q(3001), q(3001), q(3001), q(3001, False), q(5000, False)])
    assert cache.inserted == [3001, 5000], "HINT: insert on a miss only"
    assert [r["ok"] for r in rows] == [True, True, False, False, False, False], \
        "HINT: a hit is right only if current and the request was answerable"
    s = summarize(rows, 1.0, 10.0)
    assert (s["stale_hits"], s["wrong_intent_hits"]) == (1, 1), "HINT: two different failures"
    assert s["hit_share"] == pytest.approx(4 / 6) and s["success"] == pytest.approx(2 / 6)
    assert s["hits"]["success"] == 0.25 and s["misses"]["success"] == 0.5, "HINT: report them apart"
    assert s["cost_per_request"] == pytest.approx((6 * 1 + 2 * 10) / 6), "HINT: lookup is always paid"
    assert s["cost_per_success"] == pytest.approx(26 / 2)
    assert feasible(s, s["success_interval"][0]) and not feasible(s, s["success"]), \
        "HINT: gate on the lower bound"
