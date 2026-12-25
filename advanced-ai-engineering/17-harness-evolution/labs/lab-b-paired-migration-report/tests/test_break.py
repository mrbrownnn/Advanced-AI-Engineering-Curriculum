import random

import pytest

import bugged_blocks
import data


def test_summary_counts_independent_users():
    rows = data.generate(11, n_users=60, repeats=4)
    got = bugged_blocks.user_summary(rows)
    assert got["n_blocks"] == len({r["user_id"] for r in rows}), \
        "HINT: compare the reported block count with what is in the log."


def test_summary_does_not_depend_on_how_the_log_was_written():
    rows = data.generate(12, n_users=60, repeats=4)
    shuffled = sorted(rows, key=lambda r: (r["user_id"], random.Random(r["item_id"]).random()))
    a, b = bugged_blocks.user_summary(rows), bugged_blocks.user_summary(shuffled)
    assert (a["lower"], a["upper"]) == pytest.approx((b["lower"], b["upper"])), \
        "HINT: the same rows in another order are the same experiment."
