"""Lab D: denominators and paired uncertainty (Lesson 9.6)."""
import numpy as np
import pytest

from evaluate import evaluate_run, paired_bootstrap, summarize

G = {"q1": {"d2": 3, "d5": 2, "d9": 1, "d4": 0, "d1": 0}, "q2": {"d3": 2, "d8": 0, "d6": 0}, "q3": {"d1": 0}}
R = {"q1": ["d4", "d2", "d7", "d9", "d1"], "q2": ["d8", "d6", "d3"], "q3": ["d1", "x"]}
HZ = "HINT: q3 has no relevant document. Exclude it from the means and report it."


def test_lesson96_three_queries():
    s = summarize(evaluate_run(R, G, 5))
    assert (s["queries"], s["scored"], s["no_relevant"]) == (3, 2, 1), HZ
    assert s["ndcg"] == pytest.approx(0.494, abs=1e-3), f"{s['ndcg']}: 0.329 would mean q3 was scored 0. {HZ}"
    assert s["mrr"] == pytest.approx(0.417, abs=1e-3), HZ
    assert s["unjudged"] == 2, "HINT: d7 in q1 and x in q3; unjudged counts cover all queries."
    fixed = summarize(evaluate_run({**R, "q2": ["d3", "d8", "d6"]}, G, 5))
    assert (fixed["ndcg"], fixed["mrr"]) == pytest.approx((0.744, 0.75), abs=1e-3), "Guided practice (a)."


def test_queries_may_not_disappear():
    with pytest.raises(ValueError):
        evaluate_run({"q1": R["q1"]}, G, 5)
    empty = summarize(evaluate_run({"q3": []}, {"q3": {}}, 5))
    assert empty["ndcg"] is None and empty["no_relevant"] == 1, HZ


def test_bootstrap_is_paired():
    rng = np.random.default_rng(0)
    base = {f"q{i}": float(v) for i, v in enumerate(rng.uniform(0, 1, 60))}      # queries differ a lot
    cand = {q: v + 0.02 + 0.01 * rng.normal() for q, v in base.items()}           # small, steady gain
    b = paired_bootstrap(base, cand)
    assert b["n"] == 60 and b["mean"] == pytest.approx(0.02, abs=0.005)
    assert 0 < b["lo"] < b["mean"] < b["hi"], f"{b}. HINT: resample query differences, not each system on its own."
    assert b["hi"] - b["lo"] < 0.01, f"{b}. HINT: the large query-to-query spread cancels inside a pair."


def test_bootstrap_width_and_coverage():
    hits, width = 0, {}
    for n in (25, 100):
        w = []
        for t in range(120):
            d = np.random.default_rng(1000 + t).normal(0.1, 1.0, n)
            b = paired_bootstrap({str(i): 0.0 for i in range(n)}, {str(i): float(x) for i, x in enumerate(d)}, 400, seed=t)
            w.append(b["hi"] - b["lo"])
            hits += n == 100 and b["lo"] <= 0.1 <= b["hi"]
        width[n] = np.mean(w)
    assert 1.7 < width[25] / width[100] < 2.3, f"{width}. HINT: 4x the queries should halve the interval."
    assert width[100] == pytest.approx(2 * 1.96 / 100 ** 0.5, rel=0.06), \
        f"mean width {width[100]:.3f}. HINT: a 95% interval leaves 2.5% on EACH side."
    assert 106 <= hits <= 120, f"{hits}/120 intervals hold the true mean. HINT: resample as many pairs as you have."


def test_bootstrap_level_none_and_seed():
    a, b = {"x": 0.1, "y": None, "z": 0.3}, {"x": 0.2, "y": 0.5, "z": None}
    r = paired_bootstrap(a, b)
    assert r["n"] == 1 and r["mean"] == pytest.approx(0.1), "HINT: only complete pairs count, and n says how many."
    assert paired_bootstrap({"q": None}, {"q": 1.0})["n"] == 0
    with pytest.raises(ValueError):
        paired_bootstrap({"x": 1.0}, {"y": 1.0})
    p, q = {str(i): 0.0 for i in range(30)}, {str(i): float(i % 7) for i in range(30)}
    assert paired_bootstrap(p, q, seed=3) == paired_bootstrap(p, q, seed=3), "HINT: use the seed."
    wide, narrow = paired_bootstrap(p, q, level=0.99), paired_bootstrap(p, q, level=0.5)
    assert wide["lo"] < narrow["lo"] and wide["hi"] > narrow["hi"], "HINT: use the level."
