import math

import numpy as np
import torch

from topk_sets import all_sets, curve_solution, margins, realized_share, set_loss


def test_all_sets():
    s = all_sets(40, 2)
    assert s.shape == (math.comb(40, 2), 2) == (780, 2), "HINT: Lesson 4.5: 780 pairs."
    assert all_sets(4, 3).tolist() == [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]


def test_margin():
    docs = np.array([[1.], [2.], [3.], [4.]])
    sets = np.array([[2, 3], [1, 3], [0, 1], [2, 3]])
    m = margins(np.array([[1.], [1.], [-1.], [0.]]), docs, sets)
    assert m.tolist() == [1, -1, 1, 0], "HINT: worst member minus best outsider. Query 1 lets document 2 in."
    assert realized_share(np.array([[1.], [1.], [-1.], [0.]]), docs, sets) == .5, "HINT: a tie is not realized."


def test_one_dimension_only_reaches_the_two_ends():
    docs, sets = np.arange(10.)[:, None], all_sets(10, 2)
    q = np.where(sets.sum(1) > 8, 1., -1.)[:, None]
    assert np.isclose(realized_share(q, docs, sets), 2 / 45)


def test_curve_solution_realizes_every_pair_in_four_dimensions():
    q, d = curve_solution(40)
    assert q.shape == (780, 4) and d.shape == (40, 4)
    x = np.linspace(-1, 1, 40)
    np.testing.assert_allclose(d, np.stack([x, x**2, x**3, x**4], 1), err_msg="HINT: powers 1 to 4 of x.")
    assert realized_share(q, d, all_sets(40, 2)) == 1, "HINT: compare your expansion with the polynomial at x = 0.5."
    a, b = x[3], x[17]
    row = all_sets(40, 2).tolist().index([3, 17])
    np.testing.assert_allclose(q[row] @ d.T - (a * b)**2, -(x - a)**2 * (x - b)**2, atol=1e-12,
                               err_msg="HINT: scores equal the polynomial, up to the constant you dropped.")


def test_set_loss_matches_the_double_sum_and_is_stable():
    rng = np.random.default_rng(0)
    q, d, sets = rng.normal(size=(6, 3)), rng.normal(size=(5, 3)), all_sets(5, 2)[:6]
    s = q @ d.T
    want = np.mean([math.log(1 + sum(math.exp(s[i, o] - s[i, m]) for m in sets[i] for o in range(5) if o not in sets[i]))
                    for i in range(6)])
    got = float(set_loss(torch.tensor(q), torch.tensor(d), sets))
    assert math.isclose(got, want, rel_tol=1e-9), "HINT: 2 members x 3 outsiders give 6 terms inside the log."
    assert math.isfinite(float(set_loss(torch.tensor(q) * 1e4, torch.tensor(d), sets))), "HINT: stay in log space."
