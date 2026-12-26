"""Lab A: BM25 against the Lesson 9.1 worked numbers, plus invariants."""
import json
import math
import pathlib

import pytest
from hypothesis import given, settings, strategies as st

from bm25 import BM25Index, analyze_k, analyze_s, idf

FIX = json.loads((pathlib.Path(__file__).parents[1] / "fixtures" / "lesson91.json").read_text())
Q = FIX["query"]
HTOK = "HINT: print the analyzed tokens of the query and the document before touching k1 or b."
HIDF = "HINT: n counts documents, not occurrences. Which IDF convention adds 1 inside the log?"
HSTATE = "HINT: rebuild a fresh index from the same live documents and compare N, avgdl and n term by term."


def build(docs=FIX["docs"], **kw):
    ix = BM25Index(**kw)
    for d, t in docs.items():
        ix.add(d, t)
    return ix


def test_analyzers():
    assert analyze_k("Reset  XJ-200\tnow") == ["reset", "xj-200", "now"], HTOK
    assert analyze_s("Reset  XJ-200 - now-") == ["reset", "xj", "200", "now"], HTOK


def test_idf_conventions():
    assert idf(2, 4, "lucene") == pytest.approx(math.log(2)), HIDF
    assert idf(2, 4, "rsj") == pytest.approx(0.0), HIDF
    assert idf(3, 4, "rsj") == pytest.approx(-0.8473, abs=1e-4), HIDF
    assert all(idf(n, 50, "lucene") > 0 for n in range(51)), HIDF
    with pytest.raises(ValueError):
        idf(1, 2, "bm25")


@pytest.mark.parametrize("analyzer,kind,want,order", [
    (analyze_k, "lucene", {"d1": 1.4523, "d3": 0.8970, "d2": 0.5648}, ["d1", "d3", "d2"]),
    (analyze_s, "lucene", {"d1": 1.7430, "d3": 1.2552, "d2": 0.5957, "d4": 0.3567}, ["d1", "d3", "d2", "d4"]),
    (analyze_s, "rsj", {"d2": 0.0, "d1": -0.8473, "d4": -0.8473, "d3": -1.0131}, ["d2", "d1", "d4", "d3"]),
], ids=["K-lucene", "S-lucene", "S-rsj"])
def test_lesson91_scores(analyzer, kind, want, order):
    got = build(analyzer=analyzer, idf_kind=kind).search(Q, 10)
    assert [d for d, _ in got] == order, f"order {[d for d, _ in got]}. {HTOK} {HIDF}"
    for d, s in got:
        assert s == pytest.approx(want[d], abs=1e-3), f"{d}: {s:.4f}. {HIDF} Use explain()."


def test_guided_practice_d5():
    ix = build()
    ix.add("d5", "xj-200 xj-200 manual")
    rows = {r["term"]: r for r in ix.explain(Q, "d1")}
    assert (ix.N, ix.avgdl) == (5, pytest.approx(4.2)), HSTATE
    assert rows["xj-200"]["n"] == 3, f"d5 repeats the term but is one document. {HIDF}"
    assert rows["xj-200"]["norm"] == pytest.approx(1.1571, abs=1e-4), "HINT: norm = K in Lesson 9.1."
    assert ix.score(Q, "d1") == pytest.approx(1.4426, abs=1e-3), HIDF
    assert {r["term"]: r["tf"] for r in ix.explain("xj-200", "d5")} == {"xj-200": 2}, "HINT: tf counts occurrences."


def test_saturation_and_length():
    ix = BM25Index()
    ix.add("a", "x p p p p p p p p p")
    ix.add("b", "x x p p p p p p p p")
    ix.add("c", "x x x x x x x x x x")
    parts = [ix.explain("x", d)[0]["tf_part"] for d in "abc"]
    assert parts == pytest.approx([1.0, 1.375, 1.9643], abs=1e-3), "HINT: Lesson 9.1 'small check' at |d| = avgdl."
    flat = build(b=0.0)
    assert flat.score("firmware", "d1") == pytest.approx(flat.score("firmware", "d2")), \
        "HINT: b = 0 switches length normalization off."


def test_repeated_query_token_counts_twice():
    ix = build()
    assert ix.score("firmware firmware", "d1") == pytest.approx(2 * ix.score("firmware", "d1")), \
        "HINT: the contract counts a query token once per repetition."


def test_no_match_and_cutoff():
    ix = build()
    assert ix.search("zebra", 5) == [], "HINT: only documents with a query token are candidates."
    assert len(ix.search(Q, 1)) == 1, "HINT: k is the cutoff."
    assert ix.score("zebra", "d1") == 0, "HINT: no matching token, no contribution."


def test_ties_by_ascending_id():
    ix = build({"b": "x y", "a": "x y", "c": "x y"})
    assert [d for d, _ in ix.search("x", 3)] == ["a", "b", "c"], "HINT: equal scores need a declared order."


def test_mismatched_query_analyzer_loses_the_code():
    ix = build(analyzer=analyze_s, query_analyzer=analyze_k)
    assert ix.search("xj-200", 5) == [], \
        f"HINT: the index holds 'xj' and '200', the query asks for 'xj-200'. {HTOK}"


words = st.lists(st.sampled_from(["a", "b", "c", "d-e", "f"]), min_size=1, max_size=8).map(" ".join)


@settings(max_examples=60, deadline=None)
@given(st.lists(words, min_size=2, max_size=8), st.data())
def test_state_after_removes_equals_fresh_index(texts, data):
    docs = {f"d{i}": t for i, t in enumerate(texts)}
    ix = build(docs)
    gone = data.draw(st.lists(st.sampled_from(sorted(docs)), unique=True, max_size=len(docs) - 1))
    for d in gone:
        ix.remove(d)
    live = {d: t for d, t in docs.items() if d not in gone}
    fresh = build(live)
    assert ix.search("a b d-e", 10) == [(d, pytest.approx(s)) for d, s in fresh.search("a b d-e", 10)], HSTATE
    if gone:
        ix.add(gone[0], docs[gone[0]])
        assert ix.N == len(live) + 1, HSTATE


def test_duplicate_add_is_refused():
    ix = build()
    with pytest.raises(ValueError):
        ix.add("d1", "again")
    with pytest.raises(KeyError):
        ix.remove("nope")
