"""Lab C: citation correctness, completeness, coverage. Tables are Lesson 10.5's."""
import itertools

import pytest
from answers import Claim, Oracle, Passage, lesson_answers, make_answers
from citations import Counts, aggregate, agreement, bind_references, score_answer, supported_citations

HROW = "HINT: point to the table row that each numerator counts. Citations and claims are different units."
HMULTI = "HINT: remove one citation at a time. Does the claim still stand?"


def test_readme_answers():
    one, two, passages = lesson_answers()
    judge = Oracle(passages)
    assert score_answer(one, judge) == Counts(e=3, s=2, n=4, k=2, m=3), HROW
    assert supported_citations(two[0], judge) == ["d4", "d5"], HMULTI
    assert supported_citations(two[1], judge) == ["d6"], HMULTI
    assert score_answer(two, judge) == Counts(e=4, s=3, n=2, k=2, m=2), HROW


def test_readme_aggregation():
    agg = aggregate([Counts(3, 2, 4, 2, 3), Counts(4, 3, 2, 2, 2)])
    assert agg["correctness"]["micro"] == pytest.approx(5 / 7), "HINT: micro pools counts."
    assert agg["correctness"]["macro"] == pytest.approx(17 / 24), "HINT: macro averages per-answer ratios."
    assert agg["completeness"]["micro"] == pytest.approx(4 / 6), HROW
    assert agg["completeness"]["macro"] == pytest.approx(0.75), HROW
    assert agg["coverage"]["micro"] == pytest.approx(5 / 6), HROW


def test_zero_denominators():
    h = "HINT: read the zero-denominator rule. Undefined is not 0 and not 1."
    agg = aggregate([Counts(3, 2, 4, 2, 3), Counts(0, 0, 2, 0, 0)])
    assert agg["correctness"] == {"micro": pytest.approx(2 / 3), "macro": pytest.approx(2 / 3), "excluded": 1}, h
    assert agg["completeness"] == {"micro": pytest.approx(2 / 6), "macro": pytest.approx(0.25), "excluded": 0}, h
    assert aggregate([Counts()])["correctness"] == {"micro": None, "macro": None, "excluded": 1}, h


def test_knowledge_check_five_citations_on_three_claims():
    f = frozenset
    passages = [Passage(f"p{i}", f({x})) for i, x in enumerate("aabbc")]
    claims = [Claim("1", f("a"), ("p0", "p1")), Claim("2", f("b"), ("p2", "p3")), Claim("3", f("c"), ("p4",)),
              Claim("4", f("d"), ()), Claim("5", f("e"), ())]
    assert score_answer(claims, Oracle(passages)) == Counts(5, 5, 5, 3, 3), \
        "HINT: two passages that each entail the claim are both supported, although neither is needed."


def test_repeated_broken_and_exempt_citations():
    f = frozenset
    judge = Oracle([Passage("p", f("a"))])
    assert score_answer([Claim("1", f("a"), ("p", "p"))], judge) == Counts(1, 1, 1, 1, 1), "HINT: count a repeat once."
    assert score_answer([Claim("1", f("a"), ("[99]",))], judge) == Counts(1, 0, 1, 0, 1), \
        "HINT: a broken reference is a marker without support."
    assert score_answer([Claim("1", f("a"), ("p",), support_required=False)], judge) == Counts(), \
        "HINT: exempt claims leave every count alone."


def test_partial_support_is_not_support():
    f = frozenset
    judge = Oracle([Passage("p", f("a")), Passage("q", f("x"))])
    assert score_answer([Claim("1", f("ab"), ("p", "q"))], judge) == Counts(2, 0, 1, 0, 1), HMULTI


def test_three_way_joint_support():
    f = frozenset
    ps = [Passage(x, f(x)) for x in "abc"] + [Passage("ab", f("ab"))]
    judge = Oracle(ps)
    assert supported_citations(Claim("1", f("abc"), ("a", "b", "c")), judge) == ["a", "b", "c"], HMULTI
    assert supported_citations(Claim("1", f("abc"), ("ab", "a", "c")), judge) == ["ab", "c"], HMULTI


def test_bounds_hold_on_synthetic_answers():
    answers, passages = make_answers(100, 5)
    for claims in answers:
        c = score_answer(claims, Oracle(passages))
        assert 0 <= c.k <= c.m <= c.n and 0 <= c.s <= c.e, "HINT: completeness can never exceed coverage."


@pytest.mark.parametrize("text,want", [
    ("Cap is 90 [2][1]. Again [2].", ([2, 1], [])),
    ("Both [1, 3] and [ 4 ].", ([1, 3, 4], [])),
    ("Bad [0], [9], ok [4].", ([4], [0, 9])),
    ("See [note 3], [v2] and (5).", ([], [])),
    ("No reference.", ([], [])),
])
def test_bind_references(text, want):
    assert bind_references(text, 4) == want, "HINT: references are 1-based integers inside square brackets."


def test_agreement():
    human = [True] * 6 + [False] * 4
    judge = [True] * 5 + [False] + [True] + [False] * 3
    a = agreement(judge, human)
    assert a["false_support"] == pytest.approx(1 / 4), "HINT: the denominator is human-unsupported items."
    assert a["false_reject"] == pytest.approx(1 / 6), "HINT: the denominator is human-supported items."
    assert a["kappa"] == pytest.approx((0.8 - 0.52) / 0.48), "HINT: correct for agreement expected by chance."
    assert agreement([True, True], [True, True]) == {"false_support": None, "false_reject": 0.0, "kappa": None}, \
        "HINT: undefined quantities are None."
    lazy = agreement([True] * 10, [True] * 9 + [False])
    assert lazy["kappa"] == pytest.approx(0.0), "HINT: 90% raw agreement can carry no information."
    for bad in (([], []), ([True], [True, False])):
        with pytest.raises(ValueError):
            agreement(*bad)


def test_kappa_is_symmetric():
    for bits in itertools.product([True, False], repeat=4):
        other = [True, False, True, False]
        assert agreement(list(bits), other)["kappa"] == agreement(other, list(bits))["kappa"]
