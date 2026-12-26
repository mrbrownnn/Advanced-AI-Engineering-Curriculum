"""BREAK: starter/bugged_rebalance.py plans redundant copies of hot experts. It needs none of your code.

Measure what the plan delivers, find the cause, and fix the file in place.
"""
import numpy as np
import pytest

from bugged_rebalance import rebalance

HINT = "HINT: compare what the plan expects per device with what the devices receive for the same calls."


def calls(skew, seed, experts=256, total=16384, tokens=2048):
    w = np.random.default_rng(seed).permutation(np.arange(1, experts + 1) ** -skew)
    return np.minimum(np.rint(total * w / w.sum()), tokens).astype(int)


def delivered(plan, calls, devices):
    """Calls per device when the copies of an expert share its calls evenly."""
    load = np.zeros(devices)
    for c, where in zip(calls, plan.placement):
        load[where] += c / len(where)
    return load


@pytest.mark.parametrize("skew", [0.8, 1.2])
def test_delivered_load_is_balanced(skew):
    for seed in range(3):
        c = calls(skew, seed)
        load = delivered(rebalance(c, 64, 5), c, 64)
        gamma = load.max() / load.mean()
        assert gamma < 1.35, f"skew {skew}: delivered Gamma {gamma:.2f} with one spare slot per device. {HINT}"


@pytest.mark.parametrize("skew", [0.0, 0.4, 0.8, 1.2])
def test_placement_is_legal(skew):
    plan = rebalance(calls(skew, 1), 64, 5)
    where = [d for w in plan.placement for d in w]
    assert max(np.bincount(where, minlength=64)) <= 5 and all(len(set(w)) == len(w) >= 1 for w in plan.placement), \
        "HINT: every expert needs a copy, a device has 5 slots, and two copies on one device share nothing."


def test_no_spare_slots_means_one_copy_each():
    plan = rebalance(calls(0.8, 2), 64, 4)
    assert all(len(w) == 1 for w in plan.placement), "HINT: the fix must not change this case."
    with pytest.raises(ValueError):
        print("HINT: 256 experts do not fit in 192 slots", rebalance(calls(0.8, 2), 64, 3))
