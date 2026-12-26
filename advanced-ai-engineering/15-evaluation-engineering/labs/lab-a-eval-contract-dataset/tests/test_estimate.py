import numpy as np
import pytest

from estimate import (cell_key, cell_weighted, effects, item_weighted, item_weights,
                      overlapping_slice_sum, slice_gate, weighted_interval)
import worlda


def table(rows):
    """rows: (tags, items, passes)"""
    values, tags = [], []
    for t, n, k in rows:
        values += [1] * k + [0] * (n - k)
        tags += [t] * n
    return np.array(values), tags


EXAMPLE_A = [((), 10, 9), (("L",), 4, 3), (("N",), 2, 1), (("L", "N"), 4, 1)]
PRACTICE = [((), 15, 12), (("V",), 5, 4), (("T",), 3, 1), (("T", "V"), 2, 1)]


def test_cell_key():
    assert cell_key(()) == "none" and cell_key(("N", "L")) == "L+N", "HINT: a cell is one unique tag set."


@pytest.mark.parametrize("rows,shares,plain,raw,norm,reweighted", [
    (EXAMPLE_A, {"none": .6, "L": .2, "N": .1, "L+N": .1}, 0.70, 0.75, 0.625, 0.765),
    (PRACTICE, {"none": .5, "V": .2, "T": .2, "T+V": .1}, 0.72, 0.76, 0.704, 0.6767),
])
def test_lesson_numbers(rows, shares, plain, raw, norm, reweighted):
    values, tags = table(rows)
    cells = [cell_key(t) for t in tags]
    assert values.mean() == pytest.approx(plain)
    o = overlapping_slice_sum(values, tags)
    assert o["raw"] == pytest.approx(raw, abs=1e-3), "HINT: one slice per tag, plus the untagged items."
    assert o["normalized"] == pytest.approx(norm, abs=1e-3)
    assert o["item_counts"] > len(values) and o["weight_sum"] > 1, "HINT: which items were counted twice?"
    assert cell_weighted(values, cells, shares) == pytest.approx(reweighted, abs=1e-3)
    assert item_weighted(values, cells, shares) == pytest.approx(reweighted, abs=1e-3), "HINT: target/sample share."


def test_item_weights_and_empty_cells():
    values, tags = table(EXAMPLE_A)
    cells = [cell_key(t) for t in tags]
    w = item_weights(cells, {"none": .6, "L": .2, "N": .1, "L+N": .1})
    assert sorted(set(np.round(w, 6))) == [0.5, 1.0, 1.2]
    with pytest.raises(ValueError):
        cell_weighted(values, cells, {"none": .5, "L": .2, "N": .1, "L+N": .1, "X": .1})
    with pytest.raises(ValueError):
        item_weights(cells, {"none": 1.0})


def test_missing_is_failure():
    it = worlda.Item("i", "u", "t", "a", (), "dev", 1, 1, None)
    assert effects([it]).tolist() == [-1.0], "HINT: a request that never returned was still offered."


def test_interval_resamples_users_not_rows():
    target = {"none": 1.0}
    rng = np.random.default_rng(5)
    block = rng.normal(0, 1, 40)
    values, users = np.repeat(block, 8), np.repeat(np.arange(40), 8)
    cells = np.array(["none"] * 320)
    est, lo, hi = weighted_interval(values, cells, users, target, seed=1, n_boot=4000)
    assert est == pytest.approx(block.mean())
    user_width = 2 * 1.96 * block.std() / np.sqrt(40)
    assert hi - lo == pytest.approx(user_width, rel=0.12), "HINT: how many independent units are there?"
    assert weighted_interval(values, cells, users, target, seed=1, n_boot=4000) == (est, lo, hi)


def test_interval_coverage_over_repeated_seeds():
    """Nominal 95% percentile bootstrap with 40 users: coverage near, a bit below, 0.95."""
    target = {"a": 0.8, "b": 0.2}
    truth = 0.8 * 0.1 + 0.2 * 0.5
    hits = 0
    for seed in range(400):
        rng = np.random.default_rng(seed)
        users = np.repeat(np.arange(80), 4)
        cells = np.where(users < 40, "a", "b")
        mean = np.where(users < 40, 0.1, 0.5)
        values = mean + rng.normal(0, 0.4, 80)[users] + rng.normal(0, 0.4, 320)
        _, lo, hi = weighted_interval(values, cells, users, target, seed=seed, n_boot=500)
        hits += lo <= truth <= hi
    assert 0.90 <= hits / 400 <= 0.98, f"HINT: coverage {hits / 400}. Resample users within each cell."


def test_slice_gate():
    # Lesson 15.4, T4: one row per user, ten users.
    t4 = [1, 0, 0, 0, 0, 0, 0, 0, -1, -1]
    g = slice_gate(t4, np.arange(10), np.ones(10, bool), floor=-0.05)
    assert (g["low"], g["high"]) == pytest.approx((-0.506, 0.306), abs=1e-3)
    assert g["state"] == "undetermined"
    # repeated rows of one user add no independent evidence
    g3 = slice_gate(np.repeat(t4, 3), np.repeat(np.arange(10), 3), np.ones(30, bool), floor=-0.05)
    assert (g3["blocks"], g3["low"]) == (10, pytest.approx(g["low"])), "HINT: block = user."
    # rows outside the slice never enter
    v = np.r_[np.zeros(10), np.ones(100)]
    m = np.r_[np.ones(10, bool), np.zeros(100, bool)]
    assert slice_gate(v, np.arange(110), m, floor=0.4)["state"] == "refuted", "HINT: a gate is not a weight."
    assert slice_gate(np.ones(5), np.zeros(5), np.ones(5, bool), 0.5)["state"] == "undetermined"
    assert slice_gate(np.ones(5), np.arange(5), np.ones(5, bool), 0.5)["state"] == "pass"
