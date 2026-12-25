import random

import pytest

from analysis import classify, envelope, interaction, surface, wilson


def test_four_outcomes():
    assert classify("42", "42") == "correct" and classify("unknown", "unknown") == "correct"
    assert classify("42", "unknown") == "abstained" and classify("42", "41") == "wrong"
    assert classify("unknown", "41") == "invented", "HINT: a value for a question without an answer is its own failure"


def test_wilson():
    lo, hi = wilson(94, 117)
    assert (lo, hi) == (pytest.approx(0.722, abs=2e-3), pytest.approx(0.865, abs=2e-3)), "HINT: check the centre and the z^2/4n^2 term"
    lo, hi = wilson(40, 40)
    assert 0.90 < lo < 0.92 and hi == pytest.approx(1.0), "HINT: 40 of 40 does not prove 100%"
    assert wilson(0, 40)[0] == pytest.approx(0.0, abs=1e-12) and wilson(0, 40)[1] > 0.05


def make(rates, n=200, seed=0, shared=True):
    """rates: {(length, position): p}. shared: a seed uses one random number for all its cells."""
    rng = random.Random(seed)
    rows = []
    for s in range(n):
        u = rng.random()
        for (L, p), rate in rates.items():
            x = u if shared else rng.random()
            rows.append({"length": L, "position": p, "seed": s, "outcome": "correct" if x < rate else "wrong"})
    return rows


def test_surface_counts():
    rows = make({(1, 0): 1.0, (2, 0): 0.0}, n=10)
    s = surface(rows, ("length", "position"))
    assert s[1, 0]["k"] == 10 and s[2, 0]["k"] == 0 and s[1, 0]["n"] == 10, "HINT: one entry per cell, with its own n"
    assert surface(rows, ("position",))[(0,)]["rate"] == 0.5


def test_interaction_sign_and_size():
    r = interaction(make({(1, 0): 1.0, (9, 0): 1.0, (1, .5): 1.0, (9, .5): 0.4}), "length", (1, 9), "position", (0, .5))
    assert r["estimate"] == pytest.approx(-0.6, abs=0.1) and r["hi"] < 0, "HINT: length hurts only in the middle; is your sign right?"


def test_no_interaction_when_effects_add():
    r = interaction(make({(1, 0): 0.9, (9, 0): 0.6, (1, .5): 0.6, (9, .5): 0.3}, n=400), "length", (1, 9), "position", (0, .5))
    assert abs(r["estimate"]) < 0.08 and r["lo"] <= 0 <= r["hi"], "HINT: two main effects are not an interaction"


def test_bootstrap_uses_the_pairing():
    rates = {(1, 0): 0.5, (9, 0): 0.5, (1, .5): 0.5, (9, .5): 0.5}
    r = interaction(make(rates, n=60), "length", (1, 9), "position", (0, .5))
    assert r["hi"] - r["lo"] < 0.01, "HINT: a seed that behaves the same in all four cells carries no noise. Resample seeds, not rows."
    r = interaction(make(rates, n=60, shared=False), "length", (1, 9), "position", (0, .5))
    assert 0.2 < r["hi"] - r["lo"] < 0.8, "HINT: with independent cells the interval must be wide"


def test_interaction_refuses_incomplete_designs():
    rows = [r for r in make({(1, 0): 1, (9, 0): 1, (1, .5): 1, (9, .5): 1}, n=5) if not (r["length"] == 9 and r["position"] == .5)]
    with pytest.raises(ValueError):
        interaction(rows, "length", (1, 9), "position", (0, .5))


def test_envelope_uses_worst_position_and_lower_bound():
    assert envelope(make({(1, 0): 1, (1, .5): 1, (2, 0): 1, (2, .5): 0.5}), 0.8) == 1, "HINT: the user does not choose where the evidence lands"
    assert envelope(make({(1, 0): 1, (2, 0): 1}, n=10), 0.8) == 0, "HINT: 10 of 10 has a lower bound near 0.72"
    assert envelope(make({(1, 0): 1, (2, 0): 0.2, (4, 0): 1}), 0.8) == 1, "HINT: a pass after a failure does not extend the envelope"
    assert envelope(make({(1, 0): 0.1}), 0.8) == 0
