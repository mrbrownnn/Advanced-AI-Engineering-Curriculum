"""Lab E: what may act as a negative, and how to estimate how often that goes wrong."""
import json
import pathlib

import numpy as np
import pytest

from negatives import audit_by_rank, candidate_mask, mine_hard, percpos_keep

FIX = json.loads((pathlib.Path(__file__).parents[1] / "fixtures" / "lesson97.json").read_text())
GROUP = {"p": "P", "p-copy": "P"}
HD = "HINT: compare duplicate groups, not ids. A copy of a relevant article is relevant."


def test_mining_skips_positives_and_copies():
    r = ["p-copy", "a", "p", "b", "c", "d"]
    assert mine_hard(r, {"p"}, GROUP, 0, 2) == ["a", "b"], HD
    assert mine_hard(r, {"p"}, GROUP, 1, 2) == ["b", "c"], "HINT: drop the known positives first, then skip."
    assert mine_hard(r, {"p", "a"}, {}, 0, 9) == ["p-copy", "b", "c", "d"], "HINT: an unknown group is the id itself."


def test_candidate_mask():
    ids = ["p", "x", "p-copy", "k", "p", "y"]
    M = candidate_mask(ids, [0, 1], [{"p", "k"}, set()], GROUP)
    assert np.asarray(M).tolist() == [[False, False, True, True, True, False], [False] * 6], \
        f"HINT: column 4 is the same article as the positive in column 0, and column 0 must stay. {HD}"
    M = candidate_mask(["x", "x"], [0, 1], [set(), set()], {})
    assert np.asarray(M).tolist() == [[False, True], [True, False]], \
        "HINT: two queries with the same positive must not push each other's copy away."


def test_percpos():
    keep = percpos_keep(FIX["teacher_positive"], FIX["teacher_candidates"])
    assert keep == [1, 2, 3], "HINT: threshold 0.95 * 0.70 = 0.665; keep what is below."
    assert percpos_keep(1.0, [0.5, 0.49], ratio=0.5) == [1], "HINT: strictly below."


def test_audit_counts_and_label_budget():
    ranked = [[f"{q}-{r}" for r in range(10)] for q in range(50)]
    calls = []

    def relevant(q, d):
        calls.append(d)
        return int(d.split("-")[1]) < 2                    # ranks 1 and 2 are false negatives
    out = audit_by_rank(ranked, relevant, [0, 2, 10], 30, seed=0)
    assert [a["ranks"] for a in out] == [(1, 2), (3, 10)], "HINT: edges are 0-based slices, ranks are 1-based."
    assert [(a["population"], a["sampled"], a["rate"]) for a in out] == [(100, 30, 1.0), (400, 30, 0.0)], \
        "HINT: sample inside each band; do not mix bands."
    assert len(calls) == 60 and len(set(calls)) == 60, "HINT: one label per sampled pair, no repeats."


def test_audit_is_a_random_sample():
    ranked = [[f"{q}-0"] for q in range(400)]
    rates = [audit_by_rank(ranked, lambda q, d: q >= 200, [0, 1], 80, seed=s)[0]["rate"] for s in range(10)]
    assert np.mean(rates) == pytest.approx(0.5, abs=0.08), "HINT: the first pairs are not a random sample."
    assert len(set(rates)) > 1, "HINT: use the seed."


def test_audit_empty_band():
    out = audit_by_rank([["a"]], lambda q, d: True, [0, 1, 5], 10, seed=0)
    assert out[0]["sampled"] == 1 and out[1]["sampled"] == 0 and out[1]["rate"] is None, "HINT: no sample, no rate."
