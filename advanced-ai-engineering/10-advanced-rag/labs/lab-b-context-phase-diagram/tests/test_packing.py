"""Lab B: context assembly. The five-candidate example is Lesson 10.3's."""
import random

import pytest
from packing import containment, fill_budget, order_context, select_context
from world import Chunk, make_world

HB = "HINT: replay Lesson 10.3's five candidates with a running total."
HD = "HINT: which of document, version and text must match before two chunks are duplicates?"


def ch(cid, doc, version, tokens, text="", current=None, readable=True):
    return Chunk(cid, doc, version, current or version, readable, tokens, text or f"unique text {cid}")


K = [ch("k1", "D1", 3, 450, "the cap applies to staff on travel in region one"),
     ch("k2", "D1", 3, 400, "the cap applies to staff on travel in region"),
     ch("k3", "D2", 1, 300, current=2),
     ch("k4", "D3", 1, 350),
     ch("k5", "D2", 2, 250)]


def ids(chunks):
    return [c.chunk_id for c in chunks]


def test_readme_worked_example():
    naive, chosen = fill_budget(K, 1000), select_context(K, 1000)
    assert (ids(naive), sum(c.tokens for c in naive)) == (["k1", "k2"], 850), HB
    assert (ids(chosen), sum(c.tokens for c in chosen)) == (["k1", "k4"], 800), HB


def test_budget_boundary_and_skip():
    c = [ch("a", "A", 1, 600), ch("b", "B", 1, 500), ch("c", "C", 1, 400)]
    assert ids(fill_budget(c, 1000)) == ["a", "c"], "HINT: <= budget, and one misfit does not end the walk."
    assert fill_budget(c, 100) == [], HB


def test_containment():
    assert containment("a b c d", "a b c d e f") == 1.0, "HINT: divide by the smaller set."
    assert containment("a b b b", "a c") == 0.5, "HINT: count distinct words."
    assert containment("", "a") == 0.0


def test_different_passages_of_one_document_survive():
    c = [ch("a", "D", 1, 10, "alpha beta gamma"), ch("b", "D", 1, 10, "delta epsilon zeta")]
    assert ids(select_context(c, 100)) == ["a", "b"], HD


def test_same_text_in_another_document_survives():
    c = [ch("a", "D", 1, 10, "alpha beta gamma"), ch("b", "E", 1, 10, "alpha beta gamma")]
    assert ids(select_context(c, 100)) == ["a", "b"], HD


@pytest.mark.parametrize("bad", [dict(readable=False), dict(current=9)], ids=["unreadable", "superseded"])
def test_an_ineligible_chunk_does_not_suppress_its_eligible_copy(bad):
    c = [ch("a", "D", 1, 10, "alpha beta gamma", **bad), ch("b", "D", 1, 10, "alpha beta gamma")]
    assert ids(select_context(c, 100)) == ["b"], "HINT: decide eligibility before you compare for duplicates."


def test_overlap_threshold_is_inclusive_and_used():
    c = [ch("a", "D", 1, 10, "a b c d"), ch("b", "D", 1, 10, "a b c x")]
    assert ids(select_context(c, 100, overlap=0.75)) == ["a"], HD
    assert ids(select_context(c, 100, overlap=0.76)) == ["a", "b"], HD


def test_orders():
    c = [ch(str(i), str(i), 1, 1) for i in range(1, 6)]
    assert ids(order_context(c, "rank")) == list("12345")
    assert ids(order_context(c, "reverse")) == list("54321")
    assert ids(order_context(c, "ends")) == list("13542"), "HINT: 1 first, 2 last, 3 second, 4 second to last."
    assert ids(c) == list("12345"), "HINT: do not reorder the caller's list."
    with pytest.raises(ValueError):
        order_context(c, "random")


def test_invariants_on_random_candidates():
    chunks, _ = make_world()
    rng = random.Random(1)
    for _ in range(50):
        cand, budget = rng.sample(chunks, 30), rng.randint(0, 2500)
        out = select_context(cand, budget)
        assert sum(c.tokens for c in out) <= budget, HB
        assert all(c.readable and c.version == c.current_version for c in out), "HINT: ineligible chunk in context."
        assert [c for c in cand if c in out] == out, "HINT: keep rank order."
