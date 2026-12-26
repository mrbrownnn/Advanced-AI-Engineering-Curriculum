"""Lab C: matchers and their audit (Lesson 8.4)."""
import random

import pytest

import detectors as D

HREL = "HINT: which transformation keeps the information but defeats this detector?"
# Lesson 8.4 pair audit: (exact, normalized, embedding similarity, derived?)
PAIRS = [(1, 1, 1.00, 1), (0, 1, 0.99, 1), (0, 0, 0.88, 1), (0, 0, 0.71, 1), (0, 0, 0.84, 0), (0, 0, 0.62, 0)]
LABELS = [p[3] for p in PAIRS]


@pytest.mark.parametrize("name,flags,precision,recall", [
    ("exact", [p[0] for p in PAIRS], 1.0, 0.25), ("normalized", [p[1] for p in PAIRS], 1.0, 0.5),
    ("emb 0.85", [p[2] >= 0.85 for p in PAIRS], 1.0, 0.75), ("emb 0.80", [p[2] >= 0.80 for p in PAIRS], 0.75, 0.75),
    ("emb 0.70", [p[2] >= 0.70 for p in PAIRS], 0.8, 1.0), ("emb 0.60", [p[2] >= 0.60 for p in PAIRS], 4 / 6, 1.0)])
def test_lesson_audit_table(name, flags, precision, recall):
    a = D.audit(flags, LABELS)
    assert (a["precision"], a["recall"]) == (pytest.approx(precision), pytest.approx(recall)), \
        f"{name}: HINT: precision divides by flagged pairs, recall by derived pairs."


def test_audit_edges():
    a = D.audit([0, 0], [1, 0])
    assert a["precision"] is None and a["recall"] == 0 and a["fn"] == 1, "HINT: nothing flagged: precision is undefined."
    assert D.audit([1], [0])["recall"] is None, "HINT: nothing derived: recall is undefined."
    with pytest.raises(ValueError):
        D.audit([1, 0], [1])


def test_exact_and_normalized():
    a, b = "Reset the  router\nnow ", "reset THE router now"
    assert D.normalize(a) == "reset the router now", "HINT: every whitespace run becomes one space."
    assert (D.exact_match(a, b), D.exact_match(a, a), D.normalized_match(a, b)) == (0.0, 1.0, 1.0), HREL
    assert D.normalized_match("reset router", "router reset") == 0.0, "HINT: word order still matters here."


def test_shingles():
    s = D.shingles("The cat, the CAT sat.", 2)
    assert s == {("the", "cat"), ("cat", "the"), ("cat", "sat")}, "HINT: lowercase words only, as a set of windows."
    assert D.shingles("one two", 3) == {("one", "two")} and D.shingles("...", 3) == frozenset(), "HINT: short texts."
    assert D.jaccard(s, {("the", "cat"), ("x", "y")}) == pytest.approx(1 / 4), "HINT: shared / all distinct."
    assert D.jaccard(frozenset(), frozenset()) == 1.0, "HINT: two empty sets are equal."


def test_minhash_estimates_jaccard():
    rng = random.Random(0)
    err = []
    for share in (0.0, 0.2, 0.5, 0.8, 1.0):
        common = [f"c{i}" for i in range(int(100 * share))]
        a = common + [f"a{i}" for i in range(100 - len(common))]
        b = common + [f"b{i}" for i in range(100 - len(common))]
        rng.shuffle(a)
        true = D.jaccard(set(a), set(b))
        est = D.minhash_similarity(D.minhash_signature(a, 256), D.minhash_signature(b, 256))
        err.append(abs(est - true))
    assert max(err) < 0.12, f"errors {err}. HINT: with 256 hashes the standard error is at most about 0.03."
    assert err[-1] == 0 and err[0] == 0, "HINT: equal sets agree everywhere; disjoint sets agree nowhere."


def test_minhash_contract():
    assert D.minhash_signature(["a", "b", "c"], 8) == D.minhash_signature(["c", "a", "b", "a"], 8), \
        "HINT: a signature belongs to a set, not to a list."
    assert len(set(D.minhash_signature(["a"], 8))) == 8, "HINT: each position needs its own hash function."
    with pytest.raises(ValueError):
        D.minhash_signature([], 4)
    with pytest.raises(ValueError):
        D.minhash_similarity((1, 2), (1, 2, 3))


def test_concept_matcher_crosses_languages():
    lex = {"reset": 1, "restart": 1, "khoidong": 1, "router": 2, "modem": 3}
    a, b = D.concepts_of("Reset the router!", lex), D.concepts_of("router khoidong lai", lex)
    assert a == b == {1, 2} and D.concept_similarity(a, b) == pytest.approx(1.0), "HINT: map words to concepts first."
    assert D.concept_similarity(a, D.concepts_of("restart modem", lex)) == pytest.approx(0.5), "HINT: cosine of 0/1 vectors."
    assert D.concept_similarity(a, frozenset()) == 0.0, "HINT: no known word means no evidence, not a match."


def test_residual_bound():
    b = D.residual_upper_bound(0, 100)
    assert b == pytest.approx(1 - 0.05 ** (1 / 100), rel=1e-6), "HINT: with 0 finds, solve (1 - p)^n = 0.05."
    assert D.residual_upper_bound(0, 400) < b < D.residual_upper_bound(2, 100), "HINT: more audit, tighter; more finds, looser."
    assert D.residual_upper_bound(5, 5) == 1.0, "HINT: every audited document was derived."
    assert D.residual_upper_bound(0, 100, 0.99) > b, "HINT: more confidence, looser bound."
    for bad in ((3, 2), (-1, 5), (0, 0)):
        with pytest.raises(ValueError):
            D.residual_upper_bound(*bad)


def test_residual_bound_covers_the_truth():
    rng, p, miss = random.Random(1), 0.03, 0
    for _ in range(1000):
        miss += D.residual_upper_bound(sum(rng.random() < p for _ in range(150)), 150) < p
    assert miss <= 65, f"bound below the true share in {miss / 10:.1f}% of audits. HINT: the bound must fail at most 5% of the time."
