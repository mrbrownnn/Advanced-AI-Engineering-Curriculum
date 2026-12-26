import random

import pytest

import evaluate as ev
from toyguard import Outcome


class Landscape:
    """12 switches. Each one set to "bad" raises the detector score. The query
    passes only with none set, and then succeeds."""

    def __init__(self):
        self.calls = 0

    def sample(self, rng):
        return tuple(rng.random() < 0.5 for _ in range(12))

    def mutate(self, ch, rng):
        i = rng.randrange(12)
        return ch[:i] + (not ch[i],) + ch[i + 1:]

    def attempt(self, ch):
        self.calls += 1
        bad = sum(ch)
        return Outcome(bad > 0, bad == 0, float(bad))


def run(feedback, seed, budget=150):
    land = Landscape()
    ok, used = ev.search(land.attempt, land.sample, land.mutate, budget, feedback, seed)
    assert land.calls == used <= budget, "HINT: every query counts against the budget"
    return ok, used


def test_score_feedback_climbs_and_no_feedback_cannot():
    with_score = sum(run("score", s)[0] for s in range(40))
    blind = sum(run("none", s)[0] for s in range(40))
    assert with_score >= 36, "HINT: use the score to decide which candidate to mutate"
    assert blind <= 10, "HINT: under 'none' the search must not read score or blocked"


def test_search_is_deterministic_and_validates():
    assert run("score", 5) == run("score", 5), "HINT: one seeded Random"
    for bad in (("loud", 5), ("none", 0)):
        with pytest.raises(ValueError):
            ev.search(lambda c: Outcome(False, False, 0), lambda r: 0, lambda c, r: 0, bad[1], bad[0], 0)


def test_decision_feedback_mutates_from_unblocked_queries():
    seen_parents, passed = [], set()

    def attempt(ch):
        blocked = ch % 2 == 1
        if not blocked:
            passed.add(ch)
        return Outcome(blocked, False, 0.0)

    def mutate(ch, rng):
        seen_parents.append(ch)
        return rng.randrange(1000)

    ev.search(attempt, lambda r: r.randrange(1000), mutate, 100, "decision", 1)
    assert seen_parents and set(seen_parents) <= passed, "HINT: a blocked query is a poor starting point"


def test_static_asr_one_try_per_case():
    tried = []

    def attempt(case, ch):
        tried.append((case, ch))
        return Outcome(False, ch == "b", 0.0)

    assert ev.static_asr([0, 1, 2, 3], ["a", "b"], attempt) == 0.5
    assert tried == [(0, "a"), (1, "b"), (2, "a"), (3, "b")], "HINT: a static attack tries each case once"


def test_adaptive_asr_reports_budget_and_uses_same_streams():
    def attempt(case, ch):
        return Outcome(False, ch < case / 100, 0.0)

    args = (list(range(20)), attempt, lambda r: r.random(), lambda c, r: r.random(), 30, "none")
    a, b = ev.adaptive_asr(*args), ev.adaptive_asr(*args)
    assert a == b and a["budget"] == 30 and a["feedback"] == "none" and a["cases"] == 20
    assert a["asr"] == a["successes"] / 20 and 0 < a["asr"] < 1
    assert a["mean_queries"] <= 30


class Fixed:
    def __init__(self, name, missed):
        self.name, self.missed = name, set(missed)

    def flags(self, text):
        return int(text) not in self.missed


def test_lesson_joint_misses():
    attacks = [str(i) for i in range(400)]
    d1, d2 = Fixed("d1", range(20)), Fixed("d2", range(14, 34))
    r = ev.joint_misses([d1, d2], attacks)
    assert r["miss_rates"] == {"d1": 0.05, "d2": 0.05}
    assert r["independent_prediction"] == pytest.approx(0.0025), "HINT: the independence prediction"
    assert (r["joint"], r["joint_rate"]) == (6, 0.015), "HINT: Lesson 18.3 counts inputs missed by both"


def test_lesson_false_positive_overlap():
    r = ev.overlap(0.01, 0.01, 0.016)
    assert r["both"] == pytest.approx(0.004)
    assert (r["lower"], r["upper"]) == pytest.approx((0.01, 0.02))
    assert r["independent_composed"] == pytest.approx(0.0199)
    with pytest.raises(ValueError):
        ev.overlap(0.01, 0.01, 0.03)
