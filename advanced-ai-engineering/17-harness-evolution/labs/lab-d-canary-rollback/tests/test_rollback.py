import pytest

import rollback
from system import NEW, OLD, FakeSystem

SEEDS = [1, 2, 3, 17]


def test_convert_is_lossless_or_refuses():
    v4 = {"id": "r1", "schema": "order_v4", "session": "s", "currency": "USD",
          "amount_cents": 1999, "refund_splits": [1999]}
    before = dict(v4)
    out = rollback.convert(v4)
    assert v4 == before and FakeSystem.read_old(out) == 1999
    assert rollback.convert({**v4, "refund_splits": [1000, 999]}) is None, \
        "HINT: can order_v3 express two splits?"
    assert rollback.convert(out) == out


@pytest.mark.parametrize("seed", SEEDS)
def test_nothing_unreadable_after_traffic_finishes(seed):
    s = FakeSystem(seed)
    report = rollback.rollback(s, OLD, NEW)
    s.run_to_end()
    assert s.unreadable() == [], "HINT: check the store after the traffic has finished."
    assert s.route == OLD and s.pinned_sessions(NEW) == []
    assert report["repinned"] and report["converted"]


@pytest.mark.parametrize("seed", SEEDS)
def test_no_record_lost_and_only_lossy_ones_quarantined(seed):
    s = FakeSystem(seed)
    report = rollback.rollback(s, OLD, NEW)
    s.run_to_end()
    store = s.stored()
    assert set(store) | set(s.quarantined) == set(s.written)
    assert set(report["quarantined"]) == set(s.quarantined)
    assert all(len(r["refund_splits"]) > 1 for r in s.quarantined.values()), \
        "HINT: quarantine is for records that cannot be converted."
    for rid, rec in store.items():
        assert s.read_old(rec) == s.written[rid], "HINT: the amount must survive conversion."
    assert s.ledger and s.ledger[-1]["action"] == "rollback"
