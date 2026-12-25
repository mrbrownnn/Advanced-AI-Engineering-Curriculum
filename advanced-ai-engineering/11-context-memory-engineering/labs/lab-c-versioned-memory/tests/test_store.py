import itertools

import pytest

from memkit import KV, Outcome, Write
from memory_store import MemoryStore, View

K = ("t1", "u1", "pref:indent")


def at_v4():
    """Store holding pref:indent at version 4 = spaces, as in Lesson 11.3."""
    s = MemoryStore(KV())
    for i, v in enumerate(["2", "4", "tabs", "spaces"]):
        s.write(Write(f"w{i}", K, i or None, v), now=i)
    assert s.read(K).version == 4 and s.read(K).value == "spaces", "HINT: the first version is 1, and each accepted write adds 1"
    return s


def test_lesson_trace():
    """Rows 3-8 of the Lesson 11.4 table, executed."""
    s = at_v4()
    a1, b1 = Write("a1", K, 4, "2-spaces"), Write("b1", K, 4, "tabs")
    assert s.write(a1, 10) == Outcome("ACCEPT", 5)
    assert s.write(b1, 11) == Outcome("REJECT", 5), "HINT: b1 was built on version 4; tell it which version is stored now"
    assert s.write(a1, 12) == Outcome("DUPLICATE", 5), "HINT: a retry must get the outcome of the first attempt, not a conflict"
    assert s.write(Write("d1", K, 5, delete=True, reason="user request"), 13) == Outcome("ACCEPT", 6)
    t = s.read(K)
    assert t.deleted and t.version == 6 and t.reason == "user request"
    assert s.write(Write("j1", K, 5, "prefers 2-spaces"), 14) == Outcome("REJECT", 6), "HINT: a delayed writer must not bring it back"
    assert s.write(a1, 15) == Outcome("DUPLICATE", 5)
    s.kv.expire_ops(before=100)
    assert s.write(a1, 200) == Outcome("REJECT", 6), "HINT: without its operation ID, the base version is the remaining guard"
    assert s.read(K) == t, "HINT: nothing after the delete may change the tombstone"


def test_write_after_tombstone():
    s = at_v4()
    s.write(Write("d", K, 4, delete=True), 9)
    assert s.write(Write("n0", K, None, "tabs"), 10).decision == "REJECT", "HINT: a tombstone is a record; base None does not match it"
    assert s.write(Write("n1", K, 5, "tabs"), 11) == Outcome("ACCEPT", 6)
    assert s.read(K).value == "tabs" and not s.read(K).deleted


def test_tombstone_keeps_no_content():
    s = MemoryStore(KV())
    s.write(Write("a", K, None, "secret", source="s1:4", derived_from=((("t1", "u1", "x"), 1),)), 1)
    s.write(Write("d", K, 1, value="secret", delete=True, reason="user request", source="s1:4"), 2)
    t = s.read(K)
    assert t.value is None and t.source is None and t.derived_from == (), "HINT: a tombstone that repeats the value has deleted nothing"


def test_record_keeps_metadata():
    s = MemoryStore(KV())
    s.write(Write("a", K, None, "x", type="semantic", valid_from=3, valid_to=9, source="f", tasks=("code",)), now=5)
    r = s.read(K)
    assert (r.type, r.valid_from, r.valid_to, r.tx_time, r.source, r.tasks) == ("semantic", 3, 9, 5, "f", ("code",)), (
        "HINT: valid time comes from the write, transaction time from the store")


def test_operation_ids_belong_to_a_key():
    s = MemoryStore(KV())
    assert s.write(Write("1", K, None, "a"), 0).decision == "ACCEPT"
    other = ("t2", "u9", "pref:indent")
    assert s.write(Write("1", other, None, "b"), 0) == Outcome("ACCEPT", 1), "HINT: two clients may both call their first write '1'"


def test_rejected_write_may_retry_with_the_same_operation_id():
    s = at_v4()
    assert s.write(Write("z", K, 2, "8"), 9).decision == "REJECT"
    assert s.write(Write("z", K, 4, "8"), 9) == Outcome("ACCEPT", 5), "HINT: only accepted writes are recorded"


class RacingKV(KV):
    """Another writer commits right after our first get() of the key."""

    def __init__(self, other):
        super().__init__()
        self.other, self.armed = other, False

    def get(self, key):
        cur = super().get(key)
        if self.armed:
            self.armed = False
            assert MemoryStore(self).write(self.other, 50).decision == "ACCEPT"
        return cur


@pytest.mark.parametrize("other,want", [(Write("b", K, 1, "theirs"), Outcome("REJECT", 2)), (Write("a", K, 1, "mine"), Outcome("DUPLICATE", 2))])
def test_race_between_check_and_write(other, want):
    kv = RacingKV(other)
    s = MemoryStore(kv)
    s.write(Write("init", K, None, "x"), 0)
    kv.armed = True
    got = s.write(Write("a", K, 1, "mine"), 51)
    assert got == want, "HINT: the other writer acted between your read and your commit. Was it a competitor, or your own retry?"
    assert kv.get(K).value == other.value and kv.get(K).version == 2, "HINT: only commit() is atomic"


def feed():
    s = at_v4()
    s.write(Write("d", K, 4, delete=True), 9)
    return s.kv.changes


def test_view_converges_in_any_order_with_duplicates():
    changes = feed()
    for order in itertools.permutations(changes):
        v = View()
        for r in (*order, order[0], order[1]):
            v.apply(r)
        assert v.version(K) == 5, "HINT: the view must know the newest version it has seen, tombstones included"
        assert v.search("pref indent") == [], "HINT: an older record that arrives after the tombstone must not become searchable again"


def test_view_shows_newest_live_text():
    v = View()
    for r in reversed(feed()[:4]):
        v.apply(r)
    assert [h.text for h in v.search("indent")] == ["pref:indent spaces"]


def deleted_store(views, upto=5):
    s = at_v4()
    s.write(Write("d", K, 4, delete=True), 100)
    for v in views:
        for r in s.kv.changes[:upto]:
            v.apply(r)
    return s


def test_collect_waits_for_window_and_views():
    a, b = View("index"), View("cache")
    s = deleted_store([a, b])
    assert s.collect(K, [a, b], 129, 30) == "window_open", "HINT: an old write can still be redelivered"
    late = View("lagging")
    late.apply(s.kv.changes[3])
    assert s.collect(K, [a, late], 130, 30) == "view_behind", "HINT: one view still holds version 4"
    assert s.collect(K, [a, View("empty")], 130, 30) == "view_behind", "HINT: a view that never saw the key may still receive version 4 later"
    assert s.read(K).deleted, "HINT: a refused collection changes nothing"
    assert s.collect(K, [a, b], 130, 30) == "collected" and s.read(K) is None
    assert s.collect(K, [a, b], 131, 30) == "not_a_tombstone"


def test_live_records_are_never_collected():
    s = at_v4()
    assert s.collect(K, [], 10**6, 0) == "not_a_tombstone" and s.read(K).version == 4


def test_key_can_be_created_again_after_collection():
    v = View()
    s = deleted_store([v])
    s.collect(K, [v], 200, 30)
    assert s.write(Write("new", K, None, "tabs"), 201).decision == "ACCEPT"
    v.apply(s.kv.changes[-1])
    assert [h.text for h in v.search("indent")] == ["pref:indent tabs"], "HINT: the view remembers version 5; is the new record newer than that?"


def test_version_numbers_are_not_reused_after_collection():
    s = deleted_store([])
    s.collect(K, [], 200, 30)
    old = Write("slow", K, 5, "2-spaces")          # its author read version 5 before the collection
    for i in range(8):
        assert s.write(old, 210 + i).decision == "REJECT", (
            "HINT: a delayed write matched a version number from a different life of this key. Which numbers may a new record take?")
        cur = s.read(K)
        s.write(Write(f"n{i}", K, cur.version if cur else None, f"value {i}"), 210 + i)


def test_why_collection_must_wait():
    """The first write of a key carries base None. After removal, nothing in the store contradicts it."""
    s = deleted_store([])
    s.kv.expire_ops(before=10**6)
    first = Write("w0", K, None, "2")
    assert s.write(first, 101).decision == "REJECT", "HINT: while the tombstone exists the redelivered first write is stale"
    s.kv.remove(K, 5)
    assert s.write(first, 102).decision == "ACCEPT"
