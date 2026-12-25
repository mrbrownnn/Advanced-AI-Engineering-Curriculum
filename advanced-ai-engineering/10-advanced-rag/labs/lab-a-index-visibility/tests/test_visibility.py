"""Lab A: watermarks, lag arithmetic and pinned reads. Numbers are Lesson 10.2's."""
import pytest
from substrate import Representation
from visibility import pinned_read, progress_watermark, stale_fraction, visibility_split

HW = "HINT: 'every event <= s' fails at the first hole."
HP = "HINT: choose one snapshot, then ask of each representation: can it serve exactly that?"


def test_watermark_stops_at_first_hole():
    assert progress_watermark({100, 101, 103}, base=99) == 101, HW
    assert progress_watermark({2, 3}, base=0) == 0, HW
    assert progress_watermark({1, 2, 3}) == 3, HW


def test_readme_lag_split():
    r2 = visibility_split(0.0, 11.0, 19.0)
    assert (r2["total"], r2["before_write"], r2["after_write"]) == (19.0, 11.0, 8.0), \
        "HINT: reporting only t_v - t_w hides the time before the write."
    with pytest.raises(ValueError):
        visibility_split(0.0, 11.0, 10.0)


def test_readme_stale_probe_fraction():
    probes = [(float(t), "R1" if t % 2 == 0 else "R2") for t in range(31)]
    got = stale_fraction(probes, {"R1": 12.5, "R2": 19.0})
    assert got == pytest.approx(16 / 31), "HINT: count stale probes per replica, then pool."
    assert stale_fraction([(12.5, "R1")], {"R1": 12.5}) == 0.0, "HINT: at the visible time the read is fresh."
    with pytest.raises(ValueError):
        stale_fraction([], {})


def mixed(retains):
    """Event 101 updates A v1->v2, event 102 deletes B. Lexical is at 102, vector at 100."""
    lex, vec = Representation("lexical", retains), Representation("vector", retains)
    for rep in (lex, vec):
        rep.accept(99, "A", 1)
        rep.accept(100, "B", 1)
    lex.accept(101, "A", 2)
    lex.accept(102, "B", 1, "tombstone")
    return [lex, vec]


def test_pin_100_with_retained_generation():
    r = pinned_read(mixed(True), ["A", "B"], 100, {}, base=98)
    assert (r.status, r.versions, r.stale) == ("complete", {"A": 1, "B": 1}, True), HP
    r = pinned_read(mixed(True), ["A", "B"], 100, {"B": 102}, base=98)
    assert r.versions == {"A": 1}, "HINT: a delete newer than the pin still hides the document."
    assert (r.status, r.stale, r.dropped) == ("complete", True, ()), HP


def test_pin_102_answers_from_lexical_only():
    r = pinned_read(mixed(False), ["A", "B"], 102, {"B": 102}, base=98)
    assert (r.status, r.versions, r.unavailable) == ("partial", {"A": 2}, ("vector",)), HP
    assert not r.stale, "HINT: nothing has progressed beyond 102."


def test_latest_only_stores_drop_the_disagreeing_document():
    r = pinned_read(mixed(False), ["A", "B"], 100, {"B": 102}, base=98)
    assert (r.status, r.versions, r.dropped) == ("partial", {}, ("A",)), \
        "HINT: a filter cannot bring back a version the store has overwritten."


def test_only_version_is_newer_than_the_pin():
    lex = mixed(False)[0]
    r = pinned_read([lex], ["A"], 100, {}, base=98)
    assert (r.status, r.versions, r.dropped) == ("partial", {}, ("A",)), \
        "HINT: withheld because it is too new. That is neither a usable answer nor an absent document."


def test_abstains_when_no_representation_reached_the_pin():
    r = pinned_read(mixed(True), ["A"], 103, {}, base=98)
    assert (r.status, r.versions, r.unavailable) == ("abstain", {}, ("lexical", "vector")), HP


def test_hole_makes_a_representation_unavailable():
    lex, vec = mixed(False)
    vec.accept(102, "B", 1, "tombstone")          # 101 never arrived here
    r = pinned_read([lex, vec], ["A"], 102, {"B": 102}, base=98)
    assert (r.versions, r.unavailable) == ({"A": 2}, ("vector",)), HW


def test_document_recreated_after_its_delete_is_visible():
    rep = Representation("lexical")
    rep.accept(1, "B", 1); rep.accept(2, "B", 2, "tombstone"); rep.accept(3, "B", 3)
    r = pinned_read([rep], ["B", "nope"], 3, {"B": 2})
    assert (r.status, r.versions) == ("complete", {"B": 3}), \
        "HINT: the overlay hides versions made at or before the delete, not the identity forever."


@pytest.mark.parametrize("pin,want", [(9, {"doc-7": 6, "doc-11": 1}), (8, {"doc-11": 1})])
def test_mastery_query_at_420s_never_mixes_versions(pin, want):
    lex, vec = Representation("lexical"), Representation("vector")
    for rep in (lex, vec):
        rep.accept(1, "doc-7", 4); rep.accept(2, "doc-7", 5); rep.skip(3)
        rep.accept(4, "doc-9", 8, "tombstone"); rep.accept(5, "doc-11", 1)
        rep.skip(6); rep.skip(7); rep.skip(8)
    lex.accept(9, "doc-7", 6)
    r = pinned_read([lex, vec], ["doc-7", "doc-9", "doc-11"], pin, {"doc-9": 4})
    assert (r.status, r.versions) == ("partial", want), HP
