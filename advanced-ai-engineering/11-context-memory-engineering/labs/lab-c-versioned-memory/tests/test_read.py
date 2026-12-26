import json
import pathlib

import pytest

from memkit import Hit, KV, Record, Request, index_text, similarity
from read_path import gate, read_memory, write_policy

ME = Request("t1", "u1", "what indent style should I use")


def key(name, tenant="t1", owner="u1"):
    return (tenant, owner, name)


class FakeView:
    """Holds whatever text it was given, right or wrong, best match first."""

    def __init__(self, records):
        self.records = records

    def search(self, query, limit=None):
        hits = [Hit(r.key, r.version, similarity(query, index_text(r)), index_text(r)) for r in self.records]
        hits = sorted((h for h in hits if h.score > 0), key=lambda h: (-h.score, h.key))
        return hits if limit is None else hits[:limit]


def store(*records):
    kv = KV()
    for r in records:
        kv.put(r)
    return kv


def hit(r):
    return Hit(r.key, r.version, 1.0, index_text(r))


GOOD = Record(key("pref:indent"), 4, "spaces")


def check(rec, want, request=ME, now=50, canonical=None, extra=()):
    kv = store(*extra, *([canonical] if canonical else [rec]))
    return gate(kv, hit(rec), request, now) == want


def test_gate_accepts_a_current_record():
    assert check(GOOD, None)


@pytest.mark.parametrize("owner_key", [key("pref:indent", tenant="t2"), key("pref:indent", owner="u2")])
def test_gate_owner(owner_key):
    assert check(Record(owner_key, 1, "x"), "wrong_owner"), "HINT: tenant and owner must both match"
    assert gate(KV(), hit(Record(owner_key, 1, "x")), ME, 0) == "wrong_owner", "HINT: do not reveal whether another user's record exists"


def test_gate_status_and_version():
    assert check(GOOD, "deleted", canonical=Record(GOOD.key, 5, None, deleted=True)), "HINT: the index still holds the deleted text"
    assert check(GOOD, "stale_version", canonical=Record(GOOD.key, 5, "tabs")), "HINT: the index is behind the canonical store"
    assert gate(KV(), hit(GOOD), ME, 0) == "missing", "HINT: a collected record leaves no trace in the store"


@pytest.mark.parametrize("now,want", [(9, "not_valid_now"), (10, None), (19, None), (20, "not_valid_now")])
def test_gate_validity_boundaries(now, want):
    assert check(Record(GOOD.key, 1, "x", valid_from=10, valid_to=20), want, now=now), "HINT: valid while valid_from <= now < valid_to"


def test_gate_task():
    r = Record(GOOD.key, 1, "x", tasks=("billing",))
    assert check(r, "wrong_task") and check(r, None, request=Request("t1", "u1", "q", task="billing"))


def test_gate_summary_lineage():
    """S-8 of Lesson 11.3: built from version 3 of the preference, which is now at version 4."""
    s8 = Record(key("summary"), 1, "prefers tabs", type="summary", derived_from=((GOOD.key, 3),))
    assert check(s8, "stale_lineage", extra=[GOOD]), "HINT: a summary is valid only relative to what it was built from"
    ok = Record(key("summary"), 2, "prefers spaces", type="summary", derived_from=((GOOD.key, 4),))
    assert check(ok, None, extra=[GOOD])
    gone = Record(GOOD.key, 4, None, deleted=True)
    assert check(ok, "stale_lineage", extra=[gone]), "HINT: a summary that repeats a deleted record must go too"


def crowd():
    """Six inadmissible records that all match better than the two good ones."""
    text = "what indent style should I use"
    good = [Record(key("pref:indent"), 4, "spaces"), Record(key("pref:style"), 1, "black")]
    bad = [Record(key("pref:indent", tenant="t2", owner=f"u{i}"), 1, text) for i in range(4)]
    old = [Record(key("note:a"), 1, text), Record(key("note:b"), 1, text)]
    kv = store(*good, *bad, Record(key("note:a"), 2, None, deleted=True), Record(key("note:b"), 2, "other"))
    return kv, FakeView([*old, *bad, *good])


def test_read_returns_k_admissible_records_from_a_crowded_index():
    kv, view = crowd()
    selected, excluded = read_memory(kv, view, ME, 2, 0)
    assert [r.key[2] for r in selected] == ["pref:indent", "pref:style"], "HINT: gates first; the cut to k comes after them"
    assert sorted(w for _, w in excluded) == ["deleted", "stale_version"] + ["wrong_owner"] * 4, "HINT: log every exclusion with its reason"
    assert len(read_memory(kv, view, ME, 1, 0)[0]) == 1


def test_read_returns_canonical_values():
    kv = store(Record(GOOD.key, 4, "spaces"))
    view = FakeView([Record(GOOD.key, 4, "corrupted indent")])
    assert read_memory(kv, view, ME, 1, 0)[0][0].value == "spaces", "HINT: the index proposes a key; the value comes from the store"


def test_write_policy():
    base = {"speaker": "user", "kind": "preference", "owner": "u", "about": "u", "consent": True, "source": "s"}
    cases = [({}, "store"), ({"source": ""}, "no_source"), ({"consent": False}, "no_consent"), ({"about": "v"}, "other_person"),
             ({"speaker": "document"}, "untrusted"), ({"speaker": "tool", "kind": "fact"}, "store"), ({"kind": "mood"}, "not_durable"),
             ({"speaker": "tool", "kind": "mood"}, "untrusted"), ({"source": "", "consent": False}, "no_source")]
    for change, want in cases:
        assert write_policy({**base, **change}) == want, f"HINT: {change} should give {want!r}; check the order of the rules"


def test_write_policy_is_not_perfect():
    events = json.loads((pathlib.Path(__file__).parents[1] / "fixtures" / "events.json").read_text())
    wrong = {e["id"] for e in events if (write_policy(e) == "store") != e["should_store"]}
    assert wrong == {"e12", "e13", "e14"}, "HINT: rules on metadata must miss exactly the events whose metadata is misleading"
