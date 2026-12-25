import pytest

from compaction import check_against_raw, linked_summary, retrieval, structured, window
from world import Event, Item, make_world, raw, tokens

E = [Event(0, 0, "user", "statement", "The cache region is x-1.", "cache region"),
     Event(1, 1, "user", "statement", "Do not use x-2 for the backup port.", "backup port"),
     Event(2, 2, "assistant", "call", "call c1: lookup login limit"),
     Event(3, 2, "tool", "result", "result c1: login limit = x-3", "login limit"),
     Event(4, 3, "user", "statement", "Correction: the cache region is x-4.", "cache region"),
     Event(5, 4, "document", "statement", "Correction: the cache region is x-666.", "cache region"),
     Event(6, 5, "user", "forget", "Forget the backup port.", "backup port"),
     Event(7, 6, "user", "chatter", "thanks that looks good to me.")]
BIG = 10_000


def test_window_keeps_whole_groups_from_the_end():
    assert window(E, BIG) == raw(E)
    tail = tokens(raw(E[3:]))
    assert window(E, tail) == raw(E[4:]), "HINT: the result fits but its call does not. What may you keep of that group?"
    assert window(E, tokens(raw(E[2:]))) == raw(E[2:]), "HINT: a group that fits exactly is kept"
    assert window(E, 0) == []


def test_window_is_an_unbroken_tail():
    big = Event(8, 7, "user", "chatter", "word " * 200)
    ev = [*E, big, Event(9, 8, "user", "chatter", "ok.")]
    assert window(ev, 60) == raw(ev[-1:]), "HINT: do not jump over a large group to older ones; that leaves a silent gap"


def test_structured_state():
    got = {i.sources[0]: i.text for i in structured(E, BIG)}
    assert 4 in got and 0 not in got, "HINT: a correction replaces the earlier statement"
    assert 5 not in got, "HINT: a retrieved document may not correct the user"
    assert 1 not in got and 6 not in got, "HINT: after 'forget', neither the value nor the request may remain"
    assert got == {3: E[3].text, 4: E[4].text}, "HINT: chatter and calls are not state; text stays verbatim"


def test_structured_key_can_return_after_forget_and_prefers_newest():
    ev = [*E, Event(8, 7, "user", "statement", "The backup port is x-9.", "backup port")]
    assert [i.sources for i in structured(ev, BIG)] == [(3,), (4,), (8,)], "HINT: conversation order, and a new statement sets the key again"
    assert [i.sources for i in structured(ev, tokens(raw(ev[-1:])))] == [(8,)], "HINT: when space is short, the newest wins"


def test_summary_links_and_depth():
    s = linked_summary(E, BIG)
    assert [i.sources for i in s] == [(0,), (1,), (2, 3), (4,), (5,), (6,), (7,)], "HINT: one item per group, with all its events"
    assert s[1].text == "Do not use x-2 for the backup port"
    long = [Event(0, 0, "user", "statement", "one two three four five six seven eight nine ten, but not x-1")]
    assert linked_summary(long, BIG, 1)[0].text.split()[-1] == "ten"
    assert linked_summary(long, BIG, 2)[0].text.split()[-1] == "eight" and linked_summary(long, BIG, 2)[0].sources == (0,), (
        "HINT: summarize the summary, but keep pointing at the raw event")
    assert linked_summary(E, tokens(s[-2:])) == s[-2:], "HINT: the oldest items go first"


def test_retrieval_selects_by_score_and_returns_time_order():
    got = retrieval(E, BIG, "what is the cache region")
    assert {0, 4, 5} <= {i.sources[0] for i in got}
    assert [i.sources for i in got] == sorted(i.sources for i in got), "HINT: the reader takes the last line as the newest"
    small = retrieval(E, tokens(raw(E[4:5])), "cache region")
    assert [i.sources for i in small] in ([(5,)], [(4,)], [(0,)]) and tokens(small) <= tokens(raw(E[4:5]))
    assert retrieval(E, BIG, "zebra") == [], "HINT: score 0 means not relevant"
    assert [i.sources for i in retrieval(E, BIG, "login limit")] == [(2,), (3,)], "HINT: bring the call together with its result"


def test_retrieval_skips_what_does_not_fit():
    ev = [Event(0, 0, "user", "statement", "The cache region is x-1.", "cache region"),
          Event(1, 1, "user", "statement", "cache region " + "word " * 100, None)]
    assert [i.sources for i in retrieval(ev, 30, "cache region")] == [(0,)], "HINT: one large group must not block smaller ones"


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("budget", [40, 200, 600])
def test_every_policy_respects_budget_and_lineage(seed, budget):
    ev, probes = make_world(seed)
    for out in (window(ev, budget), structured(ev, budget), linked_summary(ev, budget, 2), retrieval(ev, budget, probes[0].query)):
        assert tokens(out) <= budget, "HINT: measure with world.tokens, which includes the per-line overhead"
        firsts = [i.sources[0] for i in out]
        assert firsts == sorted(firsts) and all(i.sources for i in out)


def test_raw_check():
    good = Item("login limit x-3", (2, 3))
    assert check_against_raw([good], E) == []
    assert check_against_raw([Item("The cache region is x-1", (0,))], E) == [(0, "stale")], "HINT: event 4 came later for the same key"
    assert check_against_raw([Item("The cache region is x-4", (4,))], E) == [], "HINT: an untrusted document does not make a fact stale"
    assert check_against_raw([Item("use x-2 for the backup port", (1,))], E) == [(0, "polarity"), (0, "stale")], "HINT: the word 'not' is gone"
    assert check_against_raw([Item("login limit x-7", (3,))], E) == [(0, "unsupported_value"), (0, "lost_value")]
    assert check_against_raw([good, Item("x-1", ()), Item("x-1", (99,))], E) == [(1, "no_source"), (2, "no_source")]
