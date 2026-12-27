"""BREAK: starter/bugged_adapter.py runs, checks its keys, and is wrong.

Replay known actions through it, measure what comes back, and fix it in place.
"""
import numpy as np
import pytest

from bugged_adapter import VOCAB, Adapter
from dataset import load, stack

DATA = load("arm_a", 30, 10)
Q01, Q99 = np.quantile(stack(DATA.train), [0.01, 0.99], axis=0)
MASK = np.array([True] * 6 + [False])
STATS = {"arm_a": {"q01": Q01, "q99": Q99, "mask": MASK}}
BIN = (Q99 - Q01) / 255
HINT = ("HINT: replay ground-truth actions through to_ids and to_actions. Look at the signed error of values "
        "inside the bounds, in units of one bin, not only at its size.")


def test_replayed_actions_have_no_bias():
    adapter = Adapter(STATS)
    a = stack(DATA.held_out)
    error = (adapter.to_actions(adapter.to_ids(a, "arm_a"), "arm_a") - a)[:, :6] / BIN[:6]
    inside = ((a > Q01) & (a < Q99))[:, :6]
    bias = [error[inside[:, d], d].mean() for d in range(6)]
    assert np.abs(bias).max() < 0.15, f"mean signed error per dimension, in bins: {np.round(bias, 2)}. {HINT}"
    assert np.abs(error[inside]).max() < 0.5 + 1e-6, f"HINT: what is the largest error the bin layout allows? {HINT}"


def test_every_bin_returns_to_itself():
    adapter = Adapter(STATS)
    ids = np.repeat(np.arange(VOCAB - 255, VOCAB)[:, None], 7, axis=1)
    back = adapter.to_ids(adapter.to_actions(ids, "arm_a"), "arm_a")
    assert (back[:, :6] == ids[:, :6]).all(), HINT


def test_the_fix_keeps_the_trained_ids():
    adapter = Adapter(STATS)
    row = np.zeros((1, 7))
    row[0, 0], row[0, 1] = Q01[0] - 1, Q99[1] + 1
    ids = adapter.to_ids(row, "arm_a")
    assert ids[0, 0] == VOCAB - 1 and ids[0, 1] == VOCAB - 256, \
        "HINT: the weights were trained on these IDs. Repair the side that does not need retraining."
    with pytest.raises(KeyError):
        adapter.to_ids(row, "arm_c")
