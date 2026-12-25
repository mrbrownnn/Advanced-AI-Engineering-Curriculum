"""Lab E: losses against the Lesson 9.7 numbers, and gradients against finite differences."""
import json
import math
import pathlib

import numpy as np
import pytest

from losses import info_nce, margin_mse, nominal_negatives, p_any_false_negative

FIX = json.loads((pathlib.Path(__file__).parents[1] / "fixtures" / "lesson97.json").read_text())
S = [FIX["scores"]]
HG = "HINT: per logit the gradient is probability - 1[positive]; then the chain rule adds the scale, the mean adds 1/B."
HM = "HINT: a masked candidate leaves the sum completely: no loss, no probability, no gradient."


def numeric_grad(f, x, eps=1e-6):
    x, g = np.array(x, float), np.zeros_like(np.array(x, float))
    for i in np.ndindex(x.shape):
        up, dn = x.copy(), x.copy()
        up[i] += eps
        dn[i] -= eps
        g[i] = (f(up) - f(dn)) / (2 * eps)
    return g


@pytest.mark.parametrize("scale", ["1", "20", "50"])
def test_lesson97_loss(scale):
    loss, _, probs = info_nce(S, [0], float(scale))
    assert loss == pytest.approx(FIX["loss_by_scale"][scale], abs=1e-4), "HINT: logits are scale * score."
    assert probs.sum() == pytest.approx(1.0)
    if scale == "20":
        assert probs[0] == pytest.approx(FIX["probs_scale_20"], abs=1e-4), "HINT: softmax over the logits."


def test_removing_the_mined_competitor():
    loss, grad, probs = info_nce(S, [0], 20.0, mask=[[False, False, False, True]])
    assert loss == pytest.approx(0.0185, abs=1e-4), f"Guided practice. {HM}"
    assert probs[0, 3] == 0 and grad[0, 3] == 0, HM


def test_gradient_matches_finite_differences():
    rng = np.random.default_rng(0)
    X, pos = rng.uniform(-1, 1, (3, 7)), [0, 4, 2]
    mask = np.zeros((3, 7), bool)
    mask[0, 5] = mask[2, 0] = True
    for m in (None, mask):
        _, g, _ = info_nce(X, pos, 7.0, m)
        assert g == pytest.approx(numeric_grad(lambda x: info_nce(x, pos, 7.0, m)[0], X), abs=1e-5), HG


def test_low_temperature_concentrates_the_push():
    def ratio(s):
        g = info_nce(S, [0], s)[1][0]
        return g[3] / g[2]
    assert ratio(20.0) == pytest.approx(math.exp(6), rel=1e-6), f"0.6 against 0.3 at scale 20 is 403.43. {HG}"


def test_large_logits_stay_finite():
    loss, g, _ = info_nce([[0.1, 1.0]], [0], 5000.0)
    assert loss == pytest.approx(4500.0) and np.isfinite(g).all(), "HINT: subtract the largest logit before exp."


def test_mask_may_not_hide_the_positive():
    with pytest.raises(ValueError):
        info_nce(S, [0], 20.0, mask=[[True, False, False, False]])


def test_margin_mse():
    loss, gp, gn = margin_mse([0.9], [0.4], [6.0], [2.0])
    assert loss == pytest.approx(12.25), "HINT: (0.5 - 4)^2."
    assert gp[0] < 0 < gn[0], "HINT: the student margin is too small; which way must each score move?"
    assert margin_mse([0.9], [0.4], [6.0], [5.8])[0] == pytest.approx(0.09)
    rng = np.random.default_rng(1)
    a, b, c, d = rng.normal(size=(4, 5))
    _, gp, gn = margin_mse(a, b, c, d)
    assert gp == pytest.approx(numeric_grad(lambda x: margin_mse(x, b, c, d)[0], a), abs=1e-5), "HINT: mean over triplets."
    assert gn == pytest.approx(numeric_grad(lambda x: margin_mse(a, x, c, d)[0], b), abs=1e-5), "HINT: mean over triplets."
    assert margin_mse(a, b, c + 3, d + 3)[0] == pytest.approx(margin_mse(a, b, c, d)[0]), "HINT: an offset cancels."
    assert margin_mse(a, b, 3 * c, 3 * d)[0] != pytest.approx(margin_mse(a, b, c, d)[0]), "HINT: a scale does not."


def test_negative_arithmetic():
    assert nominal_negatives(4, 32, 3) == {"total": 511, "explicit": 384, "other_positives": 127}, \
        "HINT: W * B * (1 + n) columns, minus the query's own positive."
    assert nominal_negatives(4, 32, 3, gathered=False)["total"] == 127, "HINT: without gathering W plays no role."
    assert p_any_false_negative(0.10, 4) == pytest.approx(0.3439), "HINT: 1 - P(all four are valid)."
    assert p_any_false_negative(0.0, 9) == 0
