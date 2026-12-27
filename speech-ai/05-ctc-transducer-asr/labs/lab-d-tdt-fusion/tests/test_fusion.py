import math

import numpy as np
import pytest

from fusion import fused, internal_lm, term_recall, tie_mu
from tdt_toy import VOCAB, Toy

X, Y = (-1.0, -2.0, -0.4), (-1.6, -1.0, -2.0)


def test_lesson_table():
    assert math.isclose(fused(*X, 0.5, 0), -2.0) and math.isclose(fused(*Y, 0.5, 0), -2.1), "HINT: shallow fusion column."
    assert math.isclose(fused(*X, 0.5, 0.3), -1.88) and math.isclose(fused(*Y, 0.5, 0.3), -1.5), "HINT: ILME column, sign of mu."
    a = np.array([-1.0, -2.0])
    assert np.allclose(fused(a, a, a, 0.7, 0.7), a), "HINT: equal LMs with equal weights cancel."


def test_tie_mu():
    assert math.isclose(tie_mu(X, Y, 0.5), 0.0625) and math.isclose(tie_mu(Y, X, 0.5), 0.0625), "HINT: Lesson 5.6 (a)."
    with pytest.raises(ValueError):
        tie_mu(X, (-3, -1, -0.4), 0.5)


def test_internal_lm_is_a_token_distribution():
    z = Toy().logits("rnnt", None, [3, 7])
    lp = internal_lm(z, VOCAB)
    assert lp.shape == (VOCAB,) and math.isclose(np.exp(lp).sum(), 1.0), "HINT: drop the blank, then renormalise."
    assert math.isclose(lp[4] - lp[9], z[4] - z[9]), "HINT: relative token scores must not change."


def test_term_recall():
    terms = [(1, 2), (5, 6, 7)]
    assert term_recall([([1, 2, 0, 1, 2], [1, 2, 0, 1, 3]), ([5, 6, 7], [5, 6, 0, 7])], terms) == pytest.approx(1 / 3), \
        "HINT: three occurrences; one is found; a term with a hole does not count."
    assert term_recall([([1, 2], [1, 2, 1, 2])], terms) == 1.0, "HINT: extra terms are insertions, not recall above 1."
    assert term_recall([([1, 2], [0]), ([0], [1, 2])], terms) == 0.0, "HINT: match inside one utterance."
    assert math.isnan(term_recall([([0], [0])], terms))
