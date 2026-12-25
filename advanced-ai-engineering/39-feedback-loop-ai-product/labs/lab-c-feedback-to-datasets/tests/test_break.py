"""BREAK: starter/bugged_split.py runs, reports plausible counts, and breaks its contract.

Instrument it on the simulator, find what goes wrong, and fix it in place.
"""
from collections import namedtuple

import bugged_split
from sim import draw

Item = namedtuple("Item", "trace_id source_id")
HINT = ("HINT: After the split, count what training and evaluation still have in common, "
        "under every identifier that names content.")


def test_split_contract():
    _, votes, _ = draw(8000, seed=5)
    items = [Item(v.trace_id, v.source_id) for v in votes[::15]]
    train, man = bugged_split.split_train(votes, items, snapshot_day=21)
    held_t, held_s = {i.trace_id for i in items}, {i.source_id for i in items}
    assert all(v.day < 21 for v in train), HINT
    assert not [v for v in train if v.trace_id in held_t], HINT
    shared = sum(v.source_id in held_s for v in train)
    assert shared == 0, f"{shared} training votes are about content that is being evaluated. {HINT}"
    clean = [v for v in votes if v.day < 21 and v.source_id not in held_s]
    assert len(train) == len(clean), "HINT: do not throw away unrelated feedback."
    assert man["after_snapshot"] == sum(v.day >= 21 for v in votes)
    assert man["after_snapshot"] + man["in_eval"] + len(train) == len(votes)
