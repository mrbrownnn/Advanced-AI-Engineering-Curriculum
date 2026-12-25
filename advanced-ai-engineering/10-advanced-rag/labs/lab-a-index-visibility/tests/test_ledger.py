"""Lab A: acceptance rule, atomicity, tombstones. Expected decisions are the README's tables."""
import itertools
import json
import pathlib
import random

import pytest
from ledger import apply_event, collect_tombstones, decide
from substrate import KV, Event, Record

DATA = json.loads((pathlib.Path(__file__).parents[1] / "fixtures" / "readme_traces.json").read_text())
HRULE = "HINT: find the row of the Lesson 10.2 acceptance table that matches (stored, incoming)."
HRACE = "HINT: who compares the version, and can two workers both pass that comparison?"
HTOMB = "HINT: what does a delayed upsert find after the tombstone is gone?"


def ev(op, version, h, doc="d", seq=0):
    return Event(seq, op, doc, version, h)


@pytest.mark.parametrize("trace", DATA["traces"], ids=lambda t: t["name"])
def test_readme_traces(trace):
    kv = KV()
    got = [apply_event(kv, ev(*e), now=float(i)) for i, e in enumerate(trace["events"])]
    assert got == trace["decisions"], f"{trace['name']}: got {got}. {HRULE}"
    r, _ = kv.read("d")
    assert [r.state, r.version, r.content_hash] == trace["final"], HRULE
    assert kv.writes == got.count("ACCEPT"), "HINT: only one decision is allowed to write."


def test_mastery_events_1_to_9():
    kv = KV()
    for i, (t, op, doc, v, h, want) in enumerate(DATA["mastery_events"], 1):
        got = apply_event(kv, Event(i, op, doc, v, h), now=t)
        assert got == want, f"event {i}: got {got}. {HRULE}"
    assert kv.read("doc-9")[0].state == "tombstone", HTOMB


def test_first_delete_leaves_a_tombstone():
    kv = KV()
    assert apply_event(kv, ev("delete", 5, None), 1.0) == "ACCEPT", HRULE
    r, _ = kv.read("d")
    assert r is not None and (r.state, r.version, r.decided_at) == ("tombstone", 5, 1.0), HTOMB
    assert decide(r, ev("delete", 5, None)) == "DUPLICATE", HRULE


def test_same_version_with_another_op_is_a_conflict_even_if_the_hash_matches():
    live = Record(1, "h1", "live", 0.0)
    assert decide(live, ev("delete", 1, "h1")) == "CONFLICT", HRULE
    assert decide(live, ev("upsert", 1, "h1")) == "DUPLICATE", HRULE


def test_newer_write_landing_in_the_gap_is_not_overwritten():
    kv = KV()
    apply_event(kv, ev("upsert", 1, "h1"), 0.0)
    kv.interleave(lambda: apply_event(kv, ev("upsert", 3, "h3"), 1.0))
    got = apply_event(kv, ev("upsert", 2, "h2"), 1.0)
    assert kv.read("d")[0].version == 3, f"v2 overwrote v3. {HRACE}"
    assert got == "STALE", f"after losing the race the decision must be re-made, got {got}. {HRACE}"


def test_older_write_in_the_gap_does_not_lose_the_newer_event():
    kv = KV()
    kv.interleave(lambda: apply_event(kv, ev("upsert", 1, "h1"), 1.0))
    assert apply_event(kv, ev("upsert", 2, "h2"), 1.0) == "ACCEPT", HRACE
    assert kv.read("d")[0].version == 2, f"the newer event was lost. {HRACE}"


def test_two_concurrent_duplicates_write_once():
    kv, other = KV(), []
    kv.interleave(lambda: other.append(apply_event(kv, ev("create", 1, "hA"), 1.0)))
    got = apply_event(kv, ev("create", 1, "hA"), 1.0)
    assert sorted(other + [got]) == ["ACCEPT", "DUPLICATE"], f"decisions {other + [got]}. {HRACE}"
    assert kv.writes == 1, HRACE


def test_every_arrival_order_converges():
    events = [ev("create", 1, "a"), ev("upsert", 2, "b"), ev("upsert", 2, "b"), ev("delete", 3, None)]
    for order in itertools.permutations(events):
        kv, seen = KV(), []
        for i, e in enumerate(order):
            apply_event(kv, e, float(i))
            seen.append(kv.read("d")[0].version)
        assert kv.read("d")[0].state == "tombstone", f"order {[e.version for e in order]}. {HRULE}"
        assert seen == sorted(seen), "HINT: the served version must never move backwards."


def stores(**records):
    out = {}
    for name, rec in records.items():
        out[name] = KV()
        if rec:
            out[name].put("d", rec)
    return out


TOMB = Record(4, None, "tombstone", 10.0)


def test_retention_boundary_and_resurrection():
    late = ev("upsert", 3, "h3")
    s = stores(lexical=TOMB, vector=TOMB)
    assert collect_tombstones(s, now=39.9, retention_s=30.0) == [], HTOMB
    assert apply_event(s["vector"], late, 39.9) == "STALE", HTOMB
    assert collect_tombstones(s, now=40.0, retention_s=30.0) == ["d"], "HINT: retention is measured from decided_at."
    assert all(kv.read("d")[0] is None for kv in s.values()), "HINT: collect from every store."
    assert apply_event(s["vector"], late, 45.0) == "ACCEPT", \
        "HINT: Lesson 10.2 trace (b): this resurrection is the expected outcome of early collection."


@pytest.mark.parametrize("vector", [None, Record(3, "h3", "live", 0.0), Record(4, None, "tombstone", 35.0),
                                    Record(2, None, "tombstone", 10.0)],
                         ids=["no record", "still live", "too recent", "older delete"])
def test_unconverged_delete_is_never_collected(vector):
    s = stores(lexical=TOMB, vector=vector)
    assert collect_tombstones(s, now=50.0, retention_s=30.0) == [], \
        "HINT: check all representations before removing the tombstone from any of them."
    assert s["lexical"].read("d")[0] == TOMB, "HINT: leave every store unchanged."


def test_random_scripts_match_highest_version():
    rng = random.Random(7)
    for _ in range(200):
        script = [ev("delete", v, None) if rng.random() < .3 else ev("upsert", v, f"h{v}") for v in range(1, 7)]
        arrivals = script + rng.choices(script, k=5)
        rng.shuffle(arrivals)
        kv, i = KV(), 0
        while i < len(arrivals):
            if i + 1 < len(arrivals) and rng.random() < .5:
                other = arrivals[i + 1]
                kv.interleave(lambda e=other: apply_event(kv, e, 0.0))
                apply_event(kv, arrivals[i], 0.0)
                kv.interleave(None)
                apply_event(kv, other, 0.0)     # delivered again, in case the gap never opened
                i += 2
            else:
                apply_event(kv, arrivals[i], 0.0)
                i += 1
        r, _ = kv.read("d")
        want = script[-1]
        assert (r.version, r.content_hash) == (6, want.content_hash), HRACE
