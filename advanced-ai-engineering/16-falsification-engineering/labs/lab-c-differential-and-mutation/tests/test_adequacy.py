import pytest

import adequacy as ad

H = "HINT: Lesson 16.4 definitions."


def test_score_examples():
    assert ad.mutation_score(12, 20, equivalent=3, invalid=1) == 0.75, H
    assert ad.mutation_score(9, 15, equivalent=2, invalid=1) == 0.75, H
    for bad in [(1, 2, 2, 0), (3, 4, 2, 0)]:
        with pytest.raises(ValueError):
            ad.mutation_score(*bad)


def test_kill_matrix_and_triage():
    def even(m):
        if m < 0:
            raise RuntimeError("cannot run")
        return m % 2 == 0

    tests = {"even": even, "small": lambda m: m < 10}
    matrix = ad.kill_matrix({"a": 3, "b": 13, "c": 2, "d": -1, "e": 4, "f": 5}, tests)
    assert matrix["a"] == {"killers": ["even"], "invalid": False}, H
    assert matrix["b"]["killers"] == ["even", "small"], H
    assert matrix["d"] == {"killers": [], "invalid": True}, "HINT: a mutant that cannot run was not detected."
    t = ad.triage(matrix, equivalent={"e"})
    assert (t["killed"], t["survived"], t["equivalent"], t["invalid"]) == (["a", "b", "f"], ["c"], ["e"], ["d"]), H
    assert t["subsumed"] == ["b", "f"], "HINT: which killed mutants add no new information?"
    assert t["score"] == 0.75, H
    with pytest.raises(ValueError):
        ad.triage(matrix, equivalent={"a"})


def test_equivalence_compares_behaviour():
    run = lambda x, m: (x % m, x // m)
    assert ad.behaviourally_equal(3, 3, range(10), run)
    assert not ad.behaviourally_equal(3, 4, range(10), run), H
    assert not ad.behaviourally_equal(3, 4, [2, 3], run), "HINT: every scenario, not the first."
