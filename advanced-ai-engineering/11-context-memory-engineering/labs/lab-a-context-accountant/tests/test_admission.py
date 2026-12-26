import copy
import random

import pytest

import corpus
import toytok
from admission import Category, Limits, Unit, admit, atomic_groups, protocol_violations


def ledger(name, **over):
    cats, combined, reserve = corpus.load_ledger(name)
    out = [Category(**{**c, "units": [Unit(*u) for u in c["units"]]}) for c in cats]
    for c in out:
        for k, v in over.get(c.name, {}).items():
            setattr(c, k, v)
    return out, combined, reserve


def reconcile(d, limit):
    assert sum(d.placed.values()) + d.reserve + d.margin + d.unallocated == limit, (
        "HINT: placed + reserve + margin + unallocated must equal the limit exactly (Lesson 11.1, step 5)")


def test_lesson_ledger():
    cats, limit, reserve = ledger("lesson_11_1")
    d = admit(cats, Limits(limit), reserve)
    assert d.admitted and d.placed["history"] == 7900 and d.placed["evidence"] == 12000, "HINT: caps, whole units, lowest priority first"
    assert (d.margin, d.unallocated, d.reserve) == (600, 420, 2000), "HINT: only heuristic-counted categories get a margin"
    assert d.dropped_ids == ["g1", "g2", "evi28", "evi27", "evi26", "evi25"], "HINT: oldest groups, then the lowest-ranked chunks"
    reconcile(d, limit)


def test_lesson_ledger_with_smaller_limit():
    cats, _, reserve = ledger("lesson_11_1")
    d = admit(cats, Limits(30000), reserve)
    assert d.admitted and (d.placed["evidence"], d.margin, d.unallocated) == (11500, 575, 345), (
        "HINT: the margin shrinks when evidence is dropped. Recompute it after every drop.")
    assert {"g3", "g4"} <= set(d.dropped_ids) and "g5" not in d.dropped_ids, "HINT: min_units protects the most recent groups"
    reconcile(d, 30000)


def test_knowledge_check_nine_percent():
    cats, limit, reserve = ledger("lesson_11_1", evidence={"undercount": 0.09}, history={"min_units": 4})
    d = admit(cats, Limits(limit), reserve)
    assert d.admitted and d.placed["evidence"] == 11500, "HINT: 30,980 + 1,080 does not fit; one more chunk must go"
    reconcile(d, limit)


def test_section_09_ledger():
    cats, limit, reserve = ledger("section_09")
    d = admit(cats, Limits(limit), reserve)
    assert d.admitted and (d.placed["memory"], d.placed["evidence"], d.placed["history"]) == (3000, 7600, 6000), "HINT: README Section 09, reference checks"
    assert (d.margin, d.unallocated) == (304, 146), "HINT: README Section 09, reference checks"
    reconcile(d, limit)


def simple(hist, *, cap=None, prio=3, rate=0.0, **kw):
    return [Category("system", 0, [Unit("s", 10)]),
            Category("history", prio, [Unit(f"h{i}", t) for i, t in enumerate(hist)], cap=cap, drop_from="first", undercount=rate, **kw)]


@pytest.mark.parametrize("limit,dropped", [(130, []), (129, ["h0"])])
def test_exact_boundary(limit, dropped):
    d = admit(simple([50, 50]), Limits(limit), 20)
    assert d.admitted and d.dropped_ids == dropped, "HINT: the invariant is <=; exactly full is allowed, one token over is not"
    reconcile(d, limit)


def test_caps_apply_only_on_overflow():
    d = admit(simple([50, 50], cap=60), Limits(1000), 20)
    assert d.dropped_ids == [], "HINT: in the diagram a request that fits goes straight to the margin check"


def test_margin_alone_can_cause_a_drop():
    d = admit(simple([50, 50], rate=0.1), Limits(135), 20)
    assert d.dropped_ids == ["h0"] and d.margin == 5, "HINT: the request fits before the margin and not after it"


def test_reserve_is_never_reduced():
    d = admit(simple([50]), Limits(70), 40)
    assert d.reserve == 40, "HINT: the output reserve is a promise to the caller"
    d = admit([Category("system", 0, [Unit("s", 50)])], Limits(70), 40)
    assert not d.admitted and d.reason == "over_limit" and d.reserve == 40, "HINT: reject instead of shrinking the reserve"
    assert d.unallocated < 0


def test_priority_zero_and_min_units_are_hard():
    d = admit([Category("system", 0, [Unit("s", 100)], cap=50)], Limits(90), 10)
    assert not d.admitted and d.reason == "cap_unreachable" and d.dropped_ids == [], "HINT: priority 0 is never dropped, not even for a cap"
    d = admit(simple([50, 50], min_units=2), Limits(60), 10)
    assert not d.admitted and d.reason == "over_limit" and d.dropped_ids == [], "HINT: min_units is a floor"


def test_equal_priority_drops_the_later_category():
    cats = [Category("memory", 2, [Unit("m", 50)]), Category("evidence", 2, [Unit("e1", 50), Unit("e2", 50)])]
    assert admit(cats, Limits(110), 10).dropped_ids == ["e2"], "HINT: ties go to the category listed later; evidence is ranked best first"


def test_separate_input_and_output_limits():
    cats = simple([50, 50])
    assert admit(cats, Limits(input=110, output=20), 20).admitted, "HINT: with separate limits the reserve does not use input room"
    d = admit(cats, Limits(input=110, output=20), 21)
    assert not d.admitted and d.reason == "reserve_exceeds_output_limit", "HINT: check the reserve against the output limit"
    assert admit(cats, Limits(combined=125, input=110), 20).dropped_ids == ["h0"], "HINT: when both limits exist the tighter one binds"


def test_inputs_are_not_modified():
    cats = simple([50, 50])
    before = copy.deepcopy(cats)
    admit(cats, Limits(80), 10)
    assert cats == before, "HINT: work on a copy; the caller may retry with another limit"


CALLS = {"role": "assistant", "content": "", "tool_calls": [{"id": "a", "name": "f", "args": {}}, {"id": "b", "name": "f", "args": {}}]}


def res(i):
    return {"role": "tool", "tool_call_id": i, "content": "x"}


def test_parallel_calls_stay_together():
    user = {"role": "user", "content": "q"}
    msgs = [user, CALLS, res("b"), res("a"), user]
    groups = atomic_groups(msgs)
    assert [len(g) for g in groups] == [1, 3, 1], "HINT: one assistant message may open two calls; both results belong to it"
    assert sum(groups, []) == msgs
    with pytest.raises(ValueError):
        atomic_groups([user, res("a")])


def test_protocol_violations():
    user = {"role": "user", "content": "q"}
    assert protocol_violations([user, CALLS, res("a"), res("b"), user]) == []
    assert protocol_violations([res("a"), user]) == ["orphan_result:a"], "HINT: a result needs its call earlier in the prompt"
    assert protocol_violations([CALLS, res("a"), user, res("b")]) == ["missing_result:b", "orphan_result:b"], (
        "HINT: once another turn starts, an open call can no longer be answered")
    assert protocol_violations([CALLS, res("a")]) == ["missing_result:b"]


def test_dropping_groups_never_breaks_the_protocol():
    rng = random.Random(0)
    broken_by_message = 0
    for _ in range(60):
        h = corpus.history(rng)
        size = lambda m: toytok.count(m["content"]) + 5  # noqa: E731
        budget = rng.randint(50, sum(map(size, h)))
        units = [Unit(str(i), sum(map(size, g))) for i, g in enumerate(atomic_groups(h))]
        d = admit([Category("history", 3, units, drop_from="first")], Limits(input=budget), 0)
        kept = [m for i, g in enumerate(atomic_groups(h)) if str(i) in d.placed_ids["history"] for m in g]
        assert protocol_violations(kept) == [], "HINT: a dropped call left its result behind, or the other way round"
        broken_by_message += bool(protocol_violations(corpus.trim_by_message(h, budget, size)))
    assert broken_by_message > 0, "HINT: message-level trimming breaks some of these histories; does your validator see it?"
