import math

import numpy as np
import torch

from contrast import (alpha_bars, constrain, contrast, diffuse, flip_share, flips, match_bias, plausible, push_yes)

NO, YES = 0, 1


def t(*rows):
    return torch.tensor(rows, dtype=torch.float64)


def test_noise_schedule():
    a = alpha_bars()
    assert len(a) == 1000 and round(math.sqrt(a[500]), 3) == .863 and round(math.sqrt(a[999]), 3) == .285, \
        "HINT: Lesson 10.6 keeps 0.863 of the signal at step 500 and 0.285 at step 999."
    assert math.isclose(a[0], 1 - (0.5e-2 - 1e-5) / (1 + math.exp(6)) - 1e-5, rel_tol=1e-12), "HINT: entry 0 already contains one step."


def test_diffuse():
    x = np.full((40, 32, 32, 3), 2.0, dtype=np.float32)
    y = diffuse(x, 500, seed=1)
    assert y.dtype == np.float32 and y.shape == x.shape and np.array_equal(y, diffuse(x, 500, seed=1)), "HINT: float32, seeded."
    assert abs(y.mean() - 2 * .863) < .01 and abs(y.std() - .505) < .01, "HINT: both square roots; the noise is added, not mixed in."


def test_the_lesson_step():
    clean, noisy = t([2.0, 1.5]), t([2.0, .5])
    assert torch.allclose(contrast(clean, noisy, 1.0, .1), t([2.0, 2.5])), "HINT: (1 + alpha) clean - alpha noisy."
    assert torch.allclose(contrast(clean, noisy, .5, .1), t([2.0, 2.0])), "HINT: alpha 0.5 gives a tie."
    assert torch.allclose(contrast(clean, t([1.0, 1.5]), 1.0, .1), t([3.0, 1.5])), "HINT: guided practice (a)."
    assert torch.allclose(contrast(clean, noisy, 0.0, 0.0), clean), "HINT: alpha 0 is regular decoding."


def test_constraint_equals_the_probability_rule():
    x = torch.randn(200, 12, dtype=torch.float64, generator=torch.Generator().manual_seed(0)) * 3
    p = x.softmax(-1)
    for beta in (.05, .1, .5, 1.0):
        want = p >= beta * p.max(-1, keepdim=True).values - 1e-15
        assert torch.equal(plausible(x, beta), want), "HINT: p >= beta * p_max, moved to logit space, per row."
    assert plausible(x, 0.0).all(), "HINT: beta 0 switches the constraint off."
    c = constrain(x, .1)
    assert torch.equal(torch.isfinite(c), plausible(x, .1)) and torch.equal(c[plausible(x, .1)], x[plausible(x, .1)]), \
        "HINT: the constraint removes tokens; it does not change the others."


def test_implausible_tokens_cannot_win():
    clean, noisy = t([5.0, 4.0, -4.0]), t([5.0, 4.0, -40.0])
    out = contrast(clean, noisy, 1.0, .1)
    assert out[0, 2] == -math.inf and out.argmax().item() == 0, \
        "HINT: the third token has the largest contrast. The clean branch thinks it is implausible."


def test_push_yes():
    lg = t([math.log(.55), math.log(.40), math.log(.05)], [math.log(.8), math.log(.15), math.log(.05)],
           [math.log(.05), math.log(.05), math.log(.9)])
    before = lg.clone()
    out = push_yes(lg, YES, NO)
    assert out[0].argmax() == YES and torch.isinf(out[0, [0, 2]]).all(), "HINT: 0.95 mass and 0.15 gap: an unsure row becomes Yes."
    assert torch.equal(out[1:], before[1:]), "HINT: a sure row and a row that is not about yes or no stay as they are."
    assert torch.equal(lg, before), "HINT: do not write into the input."


def test_match_bias_hits_the_count():
    m = np.random.default_rng(0).normal(-1, 2, 600)
    for target in (0.0, .1, .455, .5, .9, 1.0):
        b = match_bias(m, target)
        assert (m + b > 0).sum() == round(target * 600), \
            f"target {target}: got {(m + b > 0).mean():.3f}. HINT: the bias must fall between two neighbouring margins."


def test_flips():
    before, after = list("nnnnyyyyy"), list("yyynnnyyn")
    full = {"n": "no", "y": "yes"}
    f = flips([full[x] for x in before], [full[x] for x in after], ["yes", "yes", "no", "no", "no", "yes", "no", "yes", "no"])
    assert f == {"no_to_yes": 3, "no_to_yes_right": 2, "yes_to_no": 3, "yes_to_no_right": 2}, \
        "HINT: right means that the NEW answer agrees with the label."


def test_flip_share_on_the_critique():
    for da, dy, want in ((1.5, 7.2, .604), (-2.9, 9.3, .344), (-1.7, 10.5, .419), (0, 7.5, .5), (.02, -.08, .375)):
        assert round(flip_share(da, dy), 3) == want, "HINT: Lesson 10.7, worked example. The units cancel."
    assert flip_share(.01, 0) is None, "HINT: nothing moved on balance, so the identity says nothing."
