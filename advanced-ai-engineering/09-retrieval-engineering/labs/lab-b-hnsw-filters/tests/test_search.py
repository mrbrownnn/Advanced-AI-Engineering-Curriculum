"""Lab B: layer search against the Lesson 9.3 trace, then behaviour on built graphs."""
import numpy as np
import pytest

from helpers import FIX, brute, walk, world
from hnsw_search import search, search_layer
from hnswgraph import HNSWGraph

Q, Q2 = FIX["query"], FIX["guided_query"]
HW = "HINT: a node rejected from W while W is full is never expanded. Replay the Lesson 9.3 table row by row."
HF = ("HINT: without a filter every frontier node was also offered to W. With a filter that is no longer "
      "true. What does 'worse than the worst result' mean while W still has free places?")


@pytest.mark.parametrize("ef,hits,visited", [(1, ["C"], 5), (2, ["C", "B"], 5), (3, ["D", "C", "B"], 7)])
def test_lesson93_trace(ef, hits, visited):
    got, v, complete, scored = walk(search_layer, Q, ef)
    assert got == hits, f"ef={ef}: {got}. {HW}"
    assert v == visited and complete, f"ef={ef}: visited {v}. Count each scored node once, A included. {HW}"
    assert sorted(scored) == sorted(set(scored)), "HINT: a visited node must not be scored again."


def test_guided_practice_walk():
    got, v, _, scored = walk(search_layer, Q2, 1)
    assert got == ["F"], f"{got}. {HW}"
    assert scored.index("D") > scored.index("E") and scored.index("F") > scored.index("D"), HW


def test_filtered_nodes_are_walked_through_but_never_returned():
    got, *_ = walk(search_layer, Q, 1, accept=lambda n: n == "D")
    assert got == ["D"], f"D is only reachable through nodes the filter rejects; got {got}. {HF}"
    got, *_ = walk(search_layer, Q, 2, accept=lambda n: n in "BD")
    assert got == ["D", "B"], f"two nodes are eligible and reachable; got {got}. {HF}"
    got, *_ = walk(search_layer, Q, 3, accept=lambda n: False)
    assert got == [], "HINT: accept decides what may be a result, entry points included."


def test_visit_limit_reports_an_incomplete_walk():
    got, v, complete, _ = walk(search_layer, Q, 3, visit_limit=4)
    assert not complete and v == 4, f"visited {v}, complete={complete}. HINT: check the limit before each expansion."
    assert got == ["C", "B", "E"], "HINT: keep the results found before the limit."
    assert walk(search_layer, Q, 3, visit_limit=8)[2], "HINT: 7 nodes exist; a limit of 8 is never reached."


def test_several_entry_points():
    got, v, *_ = walk(search_layer, Q, 1, start=("A", "F"))
    assert got == ["D"], f"starting at F as well reaches D. Got {got}. {HW}"
    assert walk(search_layer, Q, 1, start=("D", "A", "D"))[1] <= 7, "HINT: a repeated entry point is one visit."


def test_ann_recall_rises_with_effort_and_reaches_exact():
    g, X, qs = world()
    rec, work = [], []
    for ef in (10, 40, 800):
        rs = [search(g, q, 10, ef) for q in qs]
        rec.append(np.mean([len({n for _, n in r.hits} & set(brute(X, q, 10))) / 10 for r, q in zip(rs, qs)]))
        work.append(np.mean([r.visited for r in rs]))
        for r in rs:
            d = [x for x, _ in r.hits]
            assert len(d) == 10 and d == sorted(d), "HINT: k hits, nearest first."
    assert rec[0] <= rec[1] + 0.01 and rec[1] > 0.95 and rec[2] == 1.0, f"recall {rec}. {HW}"
    assert work[0] < work[1] < work[2], f"work {work}. HINT: a wider beam expands more nodes."
    assert work[0] < 0.4 * len(X), f"ef=10 scored {work[0]:.0f} of {len(X)} nodes. HINT: check the stop rule."


def test_descent_and_small_cases():
    empty = HNSWGraph(2, search_layer)
    assert search(empty, [0, 0], 3, 5).hits == [], "HINT: graph.entry is None before the first insert."
    empty.insert([1.0, 1.0])
    r = search(empty, [0, 0], 3, 1)
    assert [n for _, n in r.hits] == [0], "HINT: fewer nodes than k is not an error."
    g, X, qs = world()
    assert g.top >= 1, "the fixture graph should have upper levels"
    assert all(len(search(g, q, 10, 1).hits) == 10 for q in qs), "HINT: the base layer needs a beam of at least k."
    base_only = [search_layer([g.entry], 10, g.neighbors(0), g.distance_to(q)).visited for q in qs]
    full = [search(g, q, 10, 10) for q in qs]
    assert all(r.visited > g.top for r in full), "HINT: count the visits on the upper levels too."
    assert np.mean([r.visited for r in full]) < 1.5 * np.mean(base_only), \
        "HINT: pass each level's best node down as the next entry point."


def test_visit_limit_covers_all_levels():
    g, X, qs = world()
    for q in qs[:10]:
        r = search(g, q, 10, 200, visit_limit=60)
        assert not r.complete, "HINT: 60 visits cannot finish a beam of 200."
        assert r.visited < 60 + 2 * g.M + 1, f"{r.visited} visits. HINT: subtract what the descent already used."
