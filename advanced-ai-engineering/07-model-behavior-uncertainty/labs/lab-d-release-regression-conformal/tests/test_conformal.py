import math
import random
import sys
import pathlib
from fractions import Fraction

import pytest
from scipy.stats import binom

import conformal as cf

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "fixtures"))
import make_outputs  # noqa: E402

INF = math.inf
CAL = [
    [(0.91, 1), (0.62, 1), (0.40, 0)], [(0.88, 1), (0.71, 0), (0.30, 1)], [(0.95, 1), (0.80, 1)],
    [(0.84, 1), (0.52, 0), (0.45, 0)], [(0.93, 1), (0.77, 1), (0.66, 0)], [(0.79, 0), (0.60, 1)],
    [(0.90, 1), (0.58, 1), (0.35, 0)], [(0.86, 1), (0.66, 0), (0.20, 1)], [(0.97, 1), (0.83, 1), (0.50, 1)],
]
R = [0.40, 0.71, -INF, 0.52, 0.66, 0.79, 0.35, 0.66, -INF]


# (i) rank and threshold against hand-computed cases
def test_rank_is_exact():
    cases = [(9, "0.2", 8), (10, "0.2", 9), (9, "0.3", 7), (9, "0.05", 10), (9, 0.7, 3), (9, "0.4", 6),
             (99, 0.9, 10), (49, 0.1, 45), (9, Fraction(1, 10), 9)]
    for n, a, k in cases:
        assert cf.conformal_rank(n, a) == k, f"n={n}, alpha={a}. HINT: (n+1), not n, and exact fractions, not floats."
    for n, a in ((0, "0.1"), (5, 0), (5, "1")):
        with pytest.raises(ValueError):
            cf.conformal_rank(n, a)


@pytest.mark.parametrize("n", [1, 7, 10, 23, 100])
def test_rank_is_the_smallest_valid_one(n):
    for pct in range(1, 100):
        a = Fraction(pct, 100)
        k = cf.conformal_rank(n, a)
        assert Fraction(k, n + 1) >= 1 - a > Fraction(k - 1, n + 1), "HINT: k/(n+1) must reach 1 - alpha, and k-1 must not."


def test_lesson_nonconformity_table():
    assert [cf.nonconformity(c) for c in CAL] == R, "HINT: Only false claims count. An output with none of them gets -inf."


def test_lesson_thresholds():
    for a, q in (("0.2", 0.71), ("0.3", 0.66), ("0.4", 0.66), ("0.05", INF)):
        assert cf.conformal_threshold(R, a) == q, f"alpha={a}. HINT: Keep tied values and -inf in the sorted list. If k > n there is no such score."
    assert cf.conformal_threshold([-INF] * 9, "0.2") == -INF, "HINT: If calibration never saw a false claim, nothing is filtered."


def test_lesson_filter_and_ties():
    test = [(0.92, 1), (0.79, 1), (0.66, 0), (0.55, 1)]
    for q in (0.71, 0.66):
        assert cf.filter_claims(test, q) == test[:2], "HINT: A claim whose score equals q_hat is dropped."
    assert cf.filter_claims([(0.70, 0), (0.52, 1), (0.51, 0)], 0.66) == [(0.70, 0)], "HINT: The filter never looks at the label."
    assert cf.filter_claims(test, INF) == [], "HINT: An infinite threshold means abstain."
    assert cf.filter_claims([(0.0, 0)], -INF) == [(0.0, 0)], "HINT: A threshold of -inf keeps everything."


def test_event_equals_rank_event():
    rng = random.Random(0)
    for _ in range(500):
        o = [(round(rng.random(), 1), rng.random() < 0.6) for _ in range(rng.randint(1, 4))]
        q = round(rng.random(), 1)
        clean = all(ok for _, ok in cf.filter_claims(o, q))
        assert clean == (cf.nonconformity(o) <= q), "HINT: 'All kept claims are true' must be the same event as r <= q_hat."
        delivered = min(s for s, _ in o) > q
        wrong = delivered and not all(ok for _, ok in o)
        assert wrong == (cf.gate_nonconformity(o) > q), "HINT: The gate errs when it delivers an output that has a false claim."


# (ii) monotone in alpha
def test_threshold_never_rises_with_alpha():
    r = [cf.nonconformity(o["claims"]) for o in make_outputs.make(60, "in_dist", 1, digits=1)]
    qs = [cf.conformal_threshold(r, Fraction(p, 100)) for p in range(1, 100)]
    assert qs == sorted(qs, reverse=True), "HINT: Allowing more misses can only lower the bar."


# (iii) realized coverage in an exchangeable simulation
def simulate(n, alpha, trials, seed, digits, event):
    """Fresh calibration set and fresh test output in every trial."""
    pool = make_outputs.make(trials * (n + 1), "in_dist", seed, digits=digits)
    hits = 0
    for t in range(trials):
        block = [o["claims"] for o in pool[t * (n + 1):(t + 1) * (n + 1)]]
        q = cf.conformal_threshold([event(c) for c in block[:n]], alpha)
        hits += event(block[n]) <= q
    return hits


@pytest.mark.parametrize("n,alpha", [(9, "0.2"), (10, "0.2"), (19, "0.1")])
@pytest.mark.parametrize("event", ["nonconformity", "gate_nonconformity"])
def test_marginal_coverage(n, alpha, event):
    trials = 5000
    hits = simulate(n, alpha, trials, 11, 1, getattr(cf, event))
    p = binom.cdf(hits, trials, 1 - float(alpha))   # independent of your meets_target
    assert p > 1e-5, f"coverage {hits / trials:.3f} for target {1 - float(alpha)}. HINT: Far below the target. Check the rank and the event."


def test_coverage_is_not_wasted():
    """All r distinct: the test rank is uniform on 1..n+1, so coverage is exactly k/(n+1)."""
    rng, trials, n = random.Random(3), 8000, 10
    hits = 0
    for _ in range(trials):
        r = [rng.random() for _ in range(n + 1)]
        hits += r[n] <= cf.conformal_threshold(r[:n], "0.2")
    p = 9 / 11
    assert abs(hits / trials - p) < 4.5 * math.sqrt(p * (1 - p) / trials), \
        f"coverage {hits / trials:.3f}, expected {p:.3f}. HINT: A threshold one rank too high is safe but throws true claims away."


def test_meets_target_is_a_calibrated_check():
    assert cf.meets_target(3950, 5000, "0.2"), "HINT: 0.79 in 5000 trials is ordinary noise around 0.80."
    assert not cf.meets_target(3850, 5000, "0.2"), "HINT: 0.77 in 5000 trials is more than five standard errors low."
    assert cf.meets_target(39, 50, "0.2") and cf.meets_target(35, 50, "0.2"), "HINT: With 50 trials, 0.70 cannot rule out 0.80."
    assert cf.meets_target(5000, 5000, "0.2"), "HINT: The guarantee is a lower bound. High coverage never violates it."
    limit = next(h for h in range(5000) if cf.meets_target(h, 5000, "0.2"))
    assert binom.cdf(limit - 1, 5000, 0.8) < 1e-4 <= binom.cdf(limit, 5000, 0.8), "HINT: Use the exact binomial tail, not a fixed margin."


# (iv) reporting on held-out data
def test_binomial_ci():
    lo, hi = cf.binomial_ci(80, 100)
    assert binom.sf(79, 100, lo) == pytest.approx(0.025, rel=1e-3), "HINT: At the lower end, 80 or more hits has probability 2.5%."
    assert binom.cdf(80, 100, hi) == pytest.approx(0.025, rel=1e-3), "HINT: At the upper end, 80 or fewer hits has probability 2.5%."
    assert cf.binomial_ci(0, 20)[0] == 0 and cf.binomial_ci(20, 20)[1] == 1, "HINT: Handle 0 and n hits."
    assert cf.binomial_ci(20, 20)[0] < 0.9, "HINT: 20 of 20 does not prove 100%."


def test_coverage_report():
    outs = [[(0.9, 1), (0.8, 0)], [(0.9, 1), (0.2, 0)], [(0.3, 0)], [(0.6, 1), (0.7, 1), (0.1, 1)]]
    r = cf.coverage_report(outs, 0.5)
    assert (r["n"], r["hits"], r["coverage"]) == (4, 3, 0.75), "HINT: Only the first output keeps a false claim. An abstention counts as covered."
    assert r["abstention_rate"] == 0.25, "HINT: The third output keeps nothing."
    assert r["retained_fraction"] == pytest.approx(5 / 8), "HINT: Pool claims over outputs: 5 kept of 8."
    assert r["ci"] == pytest.approx(cf.binomial_ci(3, 4)), "HINT: One output is one trial."
    assert cf.coverage_report(outs, INF)["coverage"] == 1, "HINT: Always abstaining has perfect coverage and no use."
