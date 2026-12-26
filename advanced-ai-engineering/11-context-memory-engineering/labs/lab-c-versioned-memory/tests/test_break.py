"""BREAK: starter/bugged_read.py never returns a forbidden record, but it has one real bug.

Fill the index with records of other users and compare what it returns with what it should.
Fix the file in place.
"""
import bugged_read
from test_read import ME, FakeView, crowd, key, store
from memkit import Record


def test_team_read_does_not_depend_on_other_users():
    kv, view = crowd()
    names = [r.key[2] for r in bugged_read.read_memory(kv, view, ME, 2, 0)]
    assert names == ["pref:indent", "pref:style"], (
        f"returned {names}. HINT: log the number of hits after each step of read_memory. How can other users' data change this answer?")


def test_team_read_is_still_safe():
    kv, view = crowd()
    got = bugged_read.read_memory(kv, view, ME, 10, 0)
    assert len(got) == 2 and all(r.key[:2] == ("t1", "u1") and not r.deleted for r in got), "HINT: the fix must keep every gate"
    quiet = [Record(key("pref:indent"), 1, "x"), Record(key("pref:style"), 1, "y")]
    assert len(bugged_read.read_memory(store(*quiet), FakeView(quiet), ME, 1, 0)) == 1, "HINT: still at most k"
