"""Lab E: evaluation boundary, holes, and symmetric judgment expansion."""
import copy

from holdout import expand_judgments, hole_at_k, split_violations

TEST = [{"id": "t1", "text": "router crash"}, {"id": "t2", "text": "fan noise"}]


def test_clean_split():
    assert split_violations([{"id": "a", "text": "router noise"}], TEST, ["a", "dev1"]) == [], \
        "HINT: a shared word is not a duplicate query."


def test_each_leak_is_found():
    assert split_violations([{"id": "t1", "text": "x"}], TEST, []) == ["shared query id"]
    assert split_violations([{"id": "a", "text": "Crash  ROUTER"}], TEST, []) == ["duplicate query text"], \
        "HINT: lowercase, split, ignore word order."
    assert split_violations([], TEST, ["t2"]) == ["test judgments used for tuning"]
    got = split_violations([{"id": "t1", "text": "fan noise"}, {"id": "t2", "text": "fan noise"}], TEST, {"t1", "t2"})
    assert got == ["shared query id", "duplicate query text", "test judgments used for tuning"], "HINT: report each kind once."


def test_hole_at_k():
    assert hole_at_k(["a", "b", "c", "d"], {"a": 1, "c": 0}, 4) == 0.5, "HINT: judged grade 0 is not a hole."
    assert hole_at_k(["a", "b"], {"a": 1}, 10) == 0.5, "HINT: divide by the results returned."
    assert hole_at_k(["a", "b"], {"a": 1}, 1) == 0.0
    assert hole_at_k([], {}, 10) is None


def test_expansion_is_symmetric_and_cheap():
    pool = {"q": {"a": 2, "b": 0}, "r": {}}
    before = copy.deepcopy(pool)
    calls = []

    def label(q, d):
        calls.append((q, d))
        return 1
    old, new = {"q": ["a", "e", "z"], "r": ["m"]}, {"q": ["d", "c", "b"], "r": ["m"]}
    out = expand_judgments(pool, [old, new], label, 2)
    assert out == {"q": {"a": 2, "b": 0, "c": 1, "d": 1, "e": 1}, "r": {"m": 1}}, \
        "HINT: fill the top-k holes of every system; keep existing grades."
    assert sorted(calls) == [("q", "c"), ("q", "d"), ("q", "e"), ("r", "m")], "HINT: a label costs money; ask once per new pair."
    assert pool == before, "HINT: keep the original pool so that you can report both."
