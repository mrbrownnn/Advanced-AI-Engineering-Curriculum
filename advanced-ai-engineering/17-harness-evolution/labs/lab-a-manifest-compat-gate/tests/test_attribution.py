import pytest

import attribution as at

# Lesson 17.1 worked fixture: passes out of 200 frozen items.
PASSES = {frozenset(): 192, frozenset({"model"}): 190,
          frozenset({"system_prompt"}): 190, frozenset({"model", "system_prompt"}): 140}
FIELDS = ["model", "system_prompt"]


def vec(k, n=200):
    return [1] * k + [0] * (n - k)


def cells(passes=PASSES):
    return {key: vec(v) for key, v in passes.items()}


def test_worked_interaction():
    r = at.attribute(FIELDS, cells(), vec(192))
    assert r["verdict"] == "interaction" and sorted(r["causes"]) == FIELDS, \
        "HINT: compare the joint effect with the sum of the single effects."
    assert r["total"] == pytest.approx(-0.26)
    assert r["interaction"] == pytest.approx(-0.24), "HINT: difference of differences (Lesson 17.1)."


@pytest.mark.parametrize("missing", [frozenset(), frozenset({"model"}),
                                     frozenset({"system_prompt"}), frozenset(FIELDS)])
def test_missing_cell_refuses_a_cause(missing):
    c = cells()
    del c[missing]
    r = at.attribute(FIELDS, c, vec(192))
    assert r["verdict"] == "unknown" and r["causes"] == [], \
        "HINT: what can you claim when a contrast was never run?"


def test_replay_that_no_longer_matches_history_is_unknown():
    c = cells({k: v - 30 for k, v in PASSES.items()})
    r = at.attribute(FIELDS, c, vec(192))
    assert r["verdict"] == "unknown", "HINT: if the old configuration behaves differently today, " \
                                      "something you did not log has moved."


def test_single_cause_no_change_and_two_additive_causes():
    one = cells({frozenset(): 192, frozenset({"model"}): 150,
                 frozenset({"system_prompt"}): 192, frozenset(FIELDS): 150})
    r = at.attribute(FIELDS, one, vec(192))
    assert (r["verdict"], r["causes"]) == ("single", ["model"])
    flat = cells({k: 191 for k in PASSES})
    assert at.attribute(FIELDS, flat, vec(192))["verdict"] == "no_change"
    two = cells({frozenset(): 192, frozenset({"model"}): 172,
                 frozenset({"system_prompt"}): 172, frozenset(FIELDS): 152})
    r = at.attribute(FIELDS, two, vec(192))
    assert r["verdict"] == "unknown" and r["causes"] == [], \
        "HINT: two effects that simply add are not one cause."


def test_paired_drop_needs_same_items():
    with pytest.raises(ValueError):
        at.paired_drop([1, 0], [1])
    with pytest.raises(ValueError):
        at.paired_drop([], [])
    assert at.paired_drop([1, 1, 0, 0], [0, 1, 1, 1]) == pytest.approx(0.25)


def test_required_cells():
    f = ["a", "b", "c", "d", "e"]
    assert len(at.required_cells(f, "factorial")) == 32 == len(set(at.required_cells(f, "factorial")))
    ofat = at.required_cells(f)
    assert len(ofat) == 7 and frozenset(f) in ofat and frozenset() in ofat, \
        "HINT: the baseline, each field alone, and the configuration you ship."
    assert len(at.required_cells(["a"])) == 2
    with pytest.raises(ValueError):
        at.required_cells(f, "other")
