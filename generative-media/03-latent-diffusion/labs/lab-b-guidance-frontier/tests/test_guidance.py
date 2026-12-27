import numpy as np
import pytest
from hypothesis import given, strategies as st

from conditioning import cross_attention, pack_prompt
from guidance import calls_per_image, from_paper_scale, guide, needs_uncond, rescale, to_paper_scale

U, C = np.array([[0.2]]), np.array([[0.5]])
num = st.floats(-20, 20)


def test_worked_example():
    assert guide(U, C, 1)[0, 0] == pytest.approx(0.5), "HINT: w = 1 must be the plain conditional prediction."
    assert guide(U, C, 0)[0, 0] == pytest.approx(0.2), "HINT: w = 0 must be the unconditional prediction."
    assert guide(U, C, 7.5)[0, 0] == pytest.approx(2.45), "HINT: extrapolate past the conditional prediction."


@given(num, num, st.floats(0, 30))
def test_both_conventions_agree(u, c, w):
    wp = to_paper_scale(w)
    assert guide(u, c, w) == pytest.approx((1 + wp) * c - wp * u, abs=1e-8), "HINT: compare with Eq. 6 term by term."
    assert from_paper_scale(wp) == pytest.approx(w), "HINT: the two conversions must cancel."


def test_cost():
    assert calls_per_image(30, 7.5) == 60 and calls_per_image(30, 1) == 30, "HINT: Lesson GM3.4, cost line."
    assert not needs_uncond(1) and not needs_uncond(0.5) and needs_uncond(1.01), "HINT: the rule is w > 1."


def test_rescale():
    rng = np.random.default_rng(0)
    c = rng.normal(0, [[1.0], [2.0], [0.5]], (3, 64))
    g = guide(rng.normal(size=(3, 64)), c, 9.0)
    assert np.allclose(rescale(g, c, 0.0), g), "HINT: phi = 0 switches it off."
    full = rescale(g, c, 1.0)
    assert np.allclose(full.std(axis=1), c.std(axis=1)), "HINT: each image has its own standard deviation."
    assert np.allclose(rescale(g, c, 0.3), 0.3 * full + 0.7 * g), "HINT: blend the two predictions."
    assert np.allclose(np.corrcoef(full[0], g[0])[0, 1], 1), "HINT: scale the guided prediction. Keep its direction."


def test_truncation_worked_example():
    content = list(range(100, 193))                      # 95 tokens with start and end
    ids, dropped = pack_prompt(content, 77, 0, 1, 2)
    assert len(ids) == 77 and ids[0] == 0 and ids[-1] == 1, "HINT: the end token survives truncation."
    assert dropped == content[-18:] and ids[1:-1] == content[:75], "HINT: 95 - 77 tokens are lost, from the end."


@pytest.mark.parametrize("n", [0, 3, 6, 7])
def test_padding_and_the_exact_fit(n):
    content = list(range(10, 10 + n))
    ids, dropped = pack_prompt(content, 8, 0, 1, 2)
    keep = min(n, 6)
    assert ids == [0, *content[:keep], 1] + [2] * (6 - keep), "HINT: padding comes after the end token."
    assert dropped == content[keep:], "HINT: report what was lost, and only that."


def test_cross_attention():
    rng = np.random.default_rng(1)
    z, ctx = rng.normal(size=(16, 5)), rng.normal(size=(7, 6))
    wq, wk, wv = rng.normal(size=(5, 4)), rng.normal(size=(6, 4)), rng.normal(size=(6, 4))
    out, weight = cross_attention(z, ctx, wq, wk, wv)
    assert out.shape == (16, 4) and weight.shape == (16, 7), "HINT: n queries, m keys."
    assert np.allclose(weight.sum(1), 1), "HINT: normalize over the text tokens."
    ratio = np.log(weight[3, 2] / weight[3, 5])
    assert ratio == pytest.approx((z[3] @ wq) @ ((ctx[2] - ctx[5]) @ wk) / 2), \
        "HINT: scores are divided by sqrt(d), and d is the projected size."
    order = rng.permutation(7)
    assert np.allclose(cross_attention(z, ctx[order], wq, wk, wv)[0], out), "HINT: token order enters only through the embeddings."
    one, _ = cross_attention(z * 1e4, ctx[:1], wq, wk, wv)
    assert np.allclose(one, ctx[:1] @ wv), "HINT: with one token there is nothing to choose. Also check for overflow."
