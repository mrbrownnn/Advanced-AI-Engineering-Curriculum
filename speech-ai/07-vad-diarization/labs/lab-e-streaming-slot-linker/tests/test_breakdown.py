"""Pooling, the split, and the floor."""
import pytest

from breakdown import error_floor, increase_shares, pooled, split_at_cap


def session(speakers, miss, fa, confusion, total):
    return {"speakers": speakers, "miss": miss, "fa": fa, "confusion": confusion, "total": total}


S = [session(2, 1, 1, 0, 100), session(4, 3, 1, 2, 300), session(5, 2, 1, 27, 100), session(8, 2, 1, 147, 300)]


def test_pooling_weighs_by_time():
    p = pooled(S[:2])
    assert (p["miss"], p["fa"], p["confusion"], p["der"]) == pytest.approx((0.01, 0.005, 0.005, 0.02)), \
        "HINT: sum the seconds first, then divide once."


def test_split():
    below, above = split_at_cap(S, 4)
    assert below["der"] == pytest.approx(0.02) and above["der"] == pytest.approx(180 / 400), "HINT: 4 speakers fit in 4 slots."


def test_increase_shares():
    shares = increase_shares(*split_at_cap(S, 4))
    assert sum(shares.values()) == pytest.approx(1) and shares["confusion"] == pytest.approx((174 / 400 - 0.005) / 0.43)
    down = increase_shares({"miss": .05, "fa": 0, "confusion": 0, "der": .05}, {"miss": .03, "fa": 0, "confusion": .12, "der": .15})
    assert down["miss"] == pytest.approx(-0.2), "HINT: keep the sign."
    with pytest.raises(ValueError):
        increase_shares(pooled(S), pooled(S))


def test_floor():
    assert error_floor([10, 40, 30, 20], 4) == 0 and error_floor([10, 40, 30, 20], 2) == pytest.approx(0.3), \
        "HINT: the best mapping keeps the people who talk most."
    assert error_floor([5, 5], 4) == 0
