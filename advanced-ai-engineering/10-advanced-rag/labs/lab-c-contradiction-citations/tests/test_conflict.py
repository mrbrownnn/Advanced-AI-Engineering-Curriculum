"""Lab C: conflict policy. The five-source table and its answers are Lesson 10.4's."""
from dataclasses import replace

import pytest
from conflict import resolve
from sources import Source, lesson_table, majority_wins, newest_wins

HINT = ("HINT: write each source as (value, scope, valid interval, lineage, tier). "
        "Which of those fields differ between the two you are comparing?")


def src(sid, lineage, value, tier="A", scope="EU", valid="2026-01-01", version=1, **kw):
    return Source(sid, lineage, version, tier, scope, "2026-01-01", valid, value, "h-" + sid, **kw)


def test_readme_march():
    r = resolve(lesson_table(), "EU", "2026-03-15")
    assert (r.state, r.values, r.cited) == ("resolved", ("90 EUR",), ("S3",)), HINT
    assert dict(r.trace) == {"rule 1": ("S1", "S2", "S3", "S4.0", "S5"), "rule 2": ("S1", "S3", "S4.0", "S5"),
                             "rule 3": ("S1", "S3"), "rule 4": ("S3",), "rule 5": ("S3",)}, HINT
    assert r.dissent == ("S4.0", "S5"), "HINT: report lower-tier sources that disagree with the answer."


def test_readme_april_depends_on_the_declared_variant():
    r = resolve(lesson_table(), "EU", "2026-04-15")
    assert (r.state, r.values) == ("resolved", ("90 EUR",)), HINT
    r = resolve(lesson_table(), "EU", "2026-04-15", strict=True)
    assert (r.state, r.values, r.cited) == ("unresolved", ("120 EUR", "90 EUR"), ("S2", "S3")), \
        "HINT: a later general rule without a record about the specific one leaves an open question."


def test_readme_guided_practice():
    table = [replace(s, tier="A", valid_from="2026-02-01") if s.source_id == "S5" else s for s in lesson_table()]
    r = resolve(table, "EU", "2026-03-15")
    assert (r.state, r.values, r.cited) == ("unresolved", ("100 EUR", "90 EUR"), ("S3", "S5")), \
        "HINT: a later valid-from date decides only between versions of one lineage."


def test_shortcuts_give_the_readme_wrong_answer():
    for shortcut in (newest_wins, majority_wins):
        assert shortcut(lesson_table(), "EU", "2026-03-15") == "150 EUR"


def test_other_region_uses_the_global_rule():
    r = resolve(lesson_table(), "US", "2026-04-15")
    assert (r.values, r.cited) == (("120 EUR",), ("S2",)), HINT


@pytest.mark.parametrize("field,want", [("supersedes", "120 EUR"), ("confirms", "90 EUR")])
def test_an_explicit_record_settles_the_strict_case(field, want):
    table = [replace(s, **{field: getattr(s, field) + ("S3",)}) if s.source_id == "S2" else s for s in lesson_table()]
    r = resolve(table, "EU", "2026-04-15", strict=True)
    assert (r.state, r.values) == ("resolved", (want,)), "HINT: read the record on the latest general version."


def test_supersession_does_not_apply_before_it_is_valid():
    table = [replace(s, supersedes=("S1", "S3")) if s.source_id == "S2" else s for s in lesson_table()]
    assert resolve(table, "EU", "2026-03-15").values == ("90 EUR",), "HINT: publication time is not valid time."
    assert resolve(table, "EU", "2026-04-01").values == ("120 EUR",), "HINT: valid_from itself is included."


def test_validity_end_is_exclusive_and_deleted_sources_vanish():
    old = src("X", "x", "1", valid_to="2026-05-01")
    assert resolve([old], "EU", "2026-04-30").state == "resolved", HINT
    assert resolve([old], "EU", "2026-05-01").state == "no_evidence", HINT
    gone = src("Y", "y", "2", deleted=True)
    r = resolve([gone, src("Z", "z", "3", tier="C")], "EU", "2026-06-01")
    assert r.values == ("3",) and r.dissent == (), "HINT: a deleted source is neither evidence nor dissent."


def test_copy_keeps_the_owner_identity():
    owner = src("Z9", "policy", "5")
    mirror = replace(owner, source_id="A1", lineage="wiki", tier="C")
    assert resolve([mirror, owner], "EU", "2026-02-01").cited == ("Z9",), \
        "HINT: collapsing copies must not demote the authoritative one."


def test_deleted_copy_does_not_hide_a_live_copy():
    live = src("B", "p", "5", tier="B")
    gone = replace(live, source_id="A", lineage="q", tier="A", deleted=True)
    assert resolve([gone, live], "EU", "2026-02-01").cited == ("B",), HINT


def test_undated_source_cannot_outrank_a_dated_one():
    undated_a, dated_b, undated_c = src("U", "u", "1", valid=None), src("D", "d", "2", tier="B"), \
        src("C", "c", "3", tier="C", valid=None)
    r = resolve([undated_a, dated_b, undated_c], "EU", "2026-02-01")
    assert (r.state, r.cited, r.dissent) == ("unresolved", ("D", "U"), ("C",)), "HINT: reread rule 3."
    r = resolve([undated_a, undated_c], "EU", "2026-02-01")
    assert r.cited == ("U",), "HINT: with no dated source, the tier decides."


def test_same_value_from_two_lineages_is_not_a_conflict():
    r = resolve([src("P", "p", "7"), src("Q", "q", "7")], "EU", "2026-02-01")
    assert (r.state, r.values, r.cited) == ("resolved", ("7",), ("P", "Q")), "HINT: count distinct values."


def test_empty_input():
    assert resolve([], "EU", "2026-02-01").state == "no_evidence"
