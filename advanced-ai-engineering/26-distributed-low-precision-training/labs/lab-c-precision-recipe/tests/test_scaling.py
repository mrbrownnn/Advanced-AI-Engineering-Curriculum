import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from formats import E2M1, E4M3, INT4, quantize
from recipes import RECIPES, train
from scaling import (DelayedScale, block_amax, fake_quant, hadamard, quant_mx, quant_two_level, saturation_rate,
                     scale_for, zeroed_rate)

HLAG = "HINT: which step's amax may a delayed scale know?"
HBLOCK = "HINT: print one block and its scale. Did a neighbour block change it?"
HTWO = "HINT: scale the block scales with one tensor scale, round them in E4M3, and scale back."


def test_worked_examples_26_5():
    assert scale_for(3.5, E4M3) == 0.0078125 and scale_for(0.0, E4M3) == 1.0, "HINT: amax over the largest code."
    assert fake_quant(3.5, scale_for(3.5, E4M3), E4M3) == 3.5, "HINT: amax maps to 448 and back."
    x = np.ones(32)
    x[7] = 128
    out = fake_quant(x, scale_for(128, INT4), INT4)
    assert zeroed_rate(x, out) == 31 / 32 and out[7] == pytest.approx(128), "HINT: 1 / 18.29 rounds to 0."
    x[7] = 8
    assert fake_quant(x, scale_for(8, INT4), INT4)[0] == pytest.approx(8 / 7), "HINT: 0.875 rounds to code 1."


def test_delayed_scale_lags():
    d = DelayedScale(E4M3, 2)
    assert d.step(np.array([8.0]))[1] == 8 / 448, "HINT: the first call has nothing else to use."
    out, s = d.step(np.array([128.0, 1.0]))
    assert s == 8 / 448 and out[0] == 8, f"HINT: Lesson 26.5: a prior amax of 8 clips the new 128. {HLAG}"
    assert saturation_rate([128.0, 1.0], s, E4M3) == 0.5, "HINT: count elements, not size."
    scales = [d.step(np.array([1.0]))[1] * 448 for _ in range(3)]
    assert scales == [128, 128, 1], f"HINT: how long does one outlier stay in a history of 2? {HLAG}"


def test_block_amax_follows_the_axis():
    x = np.arange(16.0).reshape(4, 4) * -1
    assert block_amax(x, 2, 1)[0].tolist() == [1, 1, 3, 3], HBLOCK
    assert block_amax(x, 2, 0)[:, 0].tolist() == [4, 4, 12, 12], HBLOCK


@settings(max_examples=40, deadline=None)
@given(st.integers(0, 10 ** 6))
def test_mx_scales_are_powers_of_two_and_never_clip(seed):
    x = np.random.default_rng(seed).normal(size=64) * 10.0 ** np.random.default_rng(seed + 1).uniform(-3, 3)
    top = np.abs(x).reshape(2, 32).max(1).repeat(32)
    # Rounding down by at most half a step of the top binade is the only loss at the maximum.
    err = np.abs(quant_mx(x, E4M3) - x)
    assert (err <= np.maximum(np.abs(x) / 16, top / 448 * 2 ** -9) * (1 + 1e-9)).all(), \
        "HINT: round the scale UP to a power of two. Rounded down, the largest values clip."
    halves = quant_mx(np.r_[x[:32], x[:32] * 4], E4M3)
    assert np.array_equal(halves[32:], halves[:32] * 4), "HINT: a power-of-two scale commutes with a factor of 4."
    y = np.full(32, 5.0)
    y[1] = 4.99
    assert quant_mx(y, E4M3)[1] == 5.0 and quant_mx(np.full(32, 5.1), E4M3)[0] == 5.0, \
        "HINT: with a power-of-two scale, 5.1 falls on the grid of E4M3 itself."


def test_blocks_contain_an_outlier():
    x = np.ones(64)
    x[3] = 1e6
    for f, block in ((quant_mx, 32), (quant_two_level, 16)):
        out = f(x, E2M1)
        assert (out[:block] == 0).sum() == block - 1, HBLOCK
        assert np.allclose(out[block:], 1, rtol=0.35), HBLOCK
    assert np.array_equal(quant_mx(np.zeros(32), E4M3), np.zeros(32)), "HINT: a block of zeros needs some scale."


def test_transpose_does_not_commute():
    x = np.random.default_rng(3).normal(size=(64, 64)) * np.exp(np.random.default_rng(4).normal(size=(64, 1)) * 3)
    assert not np.array_equal(quant_mx(x, E2M1).T, quant_mx(x.T, E2M1)), "HINT: blocks run along one axis."
    assert np.array_equal(quant_mx(x, E2M1).T, quant_mx(x.T, E2M1, axis=0)), "HINT: transpose the axis too."


def test_two_level_scale_is_itself_quantized():
    x = np.r_[np.full(16, 448.0 * 6), np.full(16, 6 * 17.0)]
    assert quant_two_level(x, E2M1)[-1] == 6 * 16, f"HINT: 17 is not a value of E4M3. {HTWO}"
    assert quant_two_level(x * 3, E2M1)[-1] == pytest.approx(18 * 16), HTWO
    tiny = np.r_[np.full(16, 1e9), np.ones(16)]
    assert np.isfinite(quant_two_level(tiny, E2M1)).all(), "HINT: the docstring gives a floor for block scales."


@pytest.mark.parametrize("n", [1, 2, 16])
def test_hadamard(n):
    h = hadamard(n)
    assert np.allclose(h @ h, np.eye(n)) and np.allclose(np.abs(h), n ** -0.5), "HINT: do not forget 1 / sqrt(n)."
    one = np.zeros(n)
    one[0] = 1
    assert np.allclose(np.abs(one @ h), n ** -0.5), "HINT: one outlier must spread evenly over the block."


def test_zeroed_rate_ignores_true_zeros():
    assert zeroed_rate([0, 0, 1, 2], [0, 0, 0, 2]) == 0.5 and zeroed_rate([0, 0], [0, 0]) == 0, \
        "HINT: a zero that was zero before is not a loss."


def test_training_runs_with_every_recipe():
    base = train(RECIPES["BF16 reference"], 100)[-1]["loss"]
    for name, recipe in RECIPES.items():
        rows = train(recipe, 100)
        assert rows[-1]["loss"] < 0.5 * rows[0]["loss"], f"{name} does not learn. HINT: test your scales alone first."
    assert abs(train(RECIPES["E4M3 current"], 100)[-1]["loss"] - base) < 0.15, HBLOCK
    assert quantize(np.zeros(3), E4M3).tolist() == [0, 0, 0], "HINT: zero is a value of every format."
