"""Lab A: Lesson 9.6 worked example 1, and what the metrics must refuse to do."""
import pytest

from ir_metrics import ndcg_at_k, recall_at_k, reciprocal_rank, unjudged_at_k

Q1 = {"d2": 3, "d5": 2, "d9": 1, "d4": 0, "d1": 0}
R1 = ["d4", "d2", "d7", "d9", "d1"]
HI = "HINT: the ideal list uses all judged documents of the query, not only the retrieved ones."


def test_lesson96_q1():
    assert ndcg_at_k(R1, Q1, 5) == pytest.approx(0.4879, abs=1e-4), HI
    assert reciprocal_rank(R1, Q1, 5) == 0.5, "HINT: the first relevant document is at rank 2."
    assert recall_at_k(R1, Q1, 5) == pytest.approx(2 / 3), "HINT: three documents have grade >= 1."
    assert unjudged_at_k(R1, Q1, 5) == 1, "HINT: d4 and d1 are judged (grade 0); d7 is not."


def test_lesson96_q2_and_guided_practice():
    g = {"d3": 2, "d8": 0, "d6": 0}
    assert ndcg_at_k(["d8", "d6", "d3"], g, 5) == pytest.approx(0.5), HI
    assert reciprocal_rank(["d8", "d6", "d3"], g, 5) == pytest.approx(1 / 3)
    assert ndcg_at_k(["d3", "d8", "d6"], g, 3) == pytest.approx(1.0), HI


def test_unjudged_document_sensitivity():
    assert ndcg_at_k(R1, {**Q1, "d7": 2}, 5) == pytest.approx(0.584, abs=1e-3), HI


def test_no_relevant_document_is_undefined():
    for f in (ndcg_at_k, reciprocal_rank, recall_at_k):
        assert f(["a"], {"a": 0}, 5) is None and f([], {}, 5) is None, \
            "HINT: undefined is not zero; the caller must exclude and count the query."


def test_cutoff_and_misses():
    g = {"a": 1, "b": 1}
    assert ndcg_at_k(["a"], g, 5) < 1, f"a list that misses b cannot be ideal. {HI}"
    assert reciprocal_rank(["x", "y", "a"], g, 2) == 0.0, "HINT: rank 3 is outside k = 2."
    assert recall_at_k(["x", "a", "b"], g, 2) == 0.5, "HINT: cut at k first."
    assert ndcg_at_k(["a"], g, 1) == pytest.approx(1.0), "HINT: the ideal list is cut at k too."
