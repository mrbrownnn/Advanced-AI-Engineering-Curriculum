"""Worked numbers of Lessons 4.2, 4.3 and 4.5, and the invariants behind them."""
import itertools

import pytest
import torch
from hypothesis import given, settings, strategies as st

from quantizers import (digits_to_index, ema_step, fsq, fsq_digits, index_to_digits, nearest, rvq_decode,
                        rvq_encode, rvq_train_forward, straight_through, usage)

T = lambda v: torch.tensor(v, dtype=torch.float64)
BOOK = T([[0, 0], [1, 0], [0, 1], [3, 3]])
SIX = T([[0.2, 0.1], [0.9, 0.2], [0.1, 0.8], [1.1, -0.1], [0.6, 0.5], [-0.2, 0.3]])
SCALAR = [T([[0], [0.5], [1.0]]), T([[-0.25], [0], [0.25]]), T([[-0.1], [0], [0.1]])]
HRES = "HINT: write the residual after each level by hand for x = 0.83 (Lesson 4.3)."
HGRAD = "HINT: inspect the gradient per level, not the total loss."


def random_books(n=3, size=5, d=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(size, d, dtype=torch.float64, generator=g) / (q + 1) for q in range(n)]


def test_vq_worked_example():
    idx = nearest(SIX, BOOK)
    assert idx.tolist() == [0, 1, 2, 1, 1, 0], "HINT: compare squared distances, point by point."
    u = usage(idx, 4)
    assert u["entropy_bits"] == pytest.approx(1.459, abs=1e-3), "HINT: bits, not nats. Dead entries add 0."
    assert u["perplexity"] == pytest.approx(2.749, abs=1e-3) and (u["used"], u["dead"]) == (3, 1), \
        "HINT: perplexity is 2 to the entropy in bits."


def test_usage_guided_practice():
    u = usage(torch.tensor([0] * 4 + [1] * 3 + [2] * 2 + [3]), 8)
    assert u["entropy_bits"] == pytest.approx(1.846, abs=1e-3) and u["dead"] == 4, "HINT: size is 8, not 4."


def test_straight_through():
    z, q = SIX.clone().requires_grad_(), BOOK[nearest(SIX, BOOK)].clone().requires_grad_()
    out = straight_through(z, q)
    assert torch.allclose(out, q), "HINT: the forward value is the entry."
    w = torch.arange(12.).reshape(6, 2).double()
    (out * w).sum().backward()
    assert torch.equal(z.grad, w), "HINT: the backward pass treats quantization as the identity."
    assert q.grad is None or not q.grad.any(), "HINT: no gradient may reach the entry through this path."


def fresh_state():
    return {"count": torch.ones(4).double(), "total": BOOK.clone(), "book": BOOK.clone()}


def test_ema_moves_chosen_entries_only():
    s, idx = fresh_state(), nearest(SIX, BOOK)
    n = ema_step(s, SIX, idx, 0.9, 0.0, torch.Generator().manual_seed(0))
    assert n == 0, "HINT: a threshold of 0 turns replacement off."
    assert torch.allclose(s["count"], T([1.1, 1.2, 1.0, 0.9])), "HINT: decay the old count, add (1-decay) times the new."
    want = (0.9 * BOOK[1] + 0.1 * SIX[idx == 1].sum(0)) / 1.2
    assert torch.allclose(s["book"][1], want), "HINT: total and count need the same decay. The entry is their ratio."
    assert torch.allclose(s["book"][3], BOOK[3]), "HINT: why does an unused entry stay where it is (Knowledge Check 4.2)?"


def test_ema_never_divides_by_zero():
    s = {"count": T([0, 0, 0, 0]), "total": torch.zeros(4, 2).double(), "book": BOOK.clone()}
    ema_step(s, SIX, nearest(SIX, BOOK), 0.9, 0.0, torch.Generator())
    assert torch.isfinite(s["book"]).all() and torch.equal(s["book"][3], BOOK[3]), \
        "HINT: an entry that was never chosen has count 0."


def test_dead_entries_move_onto_data_and_stay():
    s, idx, rng = fresh_state(), nearest(SIX, BOOK), torch.Generator().manual_seed(1)
    n = ema_step(s, SIX, idx, 0.9, 0.95, rng)
    assert n == 1, "HINT: compare the updated count with the threshold."
    moved = s["book"][3].clone()
    assert (SIX == moved).all(1).any(), "HINT: move the entry to a latent of this batch."
    assert s["count"][3] == 1.0, "HINT: give the moved entry the count the contract states."
    ema_step(s, SIX[:1], torch.tensor([0]), 0.9, 0.0, rng)
    assert torch.allclose(s["book"][3], moved), "HINT: total must match the new position, or the next step undoes the move."


@pytest.mark.parametrize("x,codes,recon", [(0.83, [2, 0, 2], [1.0, 0.75, 0.85]), (0.37, [1, 0, 2], [0.5, 0.25, 0.35])])
def test_rvq_worked_examples(x, codes, recon):
    k = rvq_encode(T([[x]]), SCALAR)
    assert k.tolist() == [codes], HRES
    got = [float(rvq_decode(k, SCALAR, q)) for q in (1, 2, 3)]
    assert got == pytest.approx(recon), "HINT: decoding with q levels sums the first q entries."


def test_rvq_is_a_residual_recursion():
    books, z = random_books(), torch.randn(50, 4, dtype=torch.float64, generator=torch.Generator().manual_seed(3))
    codes = rvq_encode(z, books)
    assert codes.shape == (50, 3), "HINT: one column per level."
    for q in range(3):
        left = z - (rvq_decode(codes, books, q) if q else 0)
        assert torch.equal(codes[:, q], nearest(left, books[q])), f"level {q + 1}. {HRES}"
    assert rvq_encode(z, []).shape == (50, 0), "HINT: the contract defines the case of no levels."


def test_training_pass_agrees_with_inference():
    books, z = random_books(), torch.randn(20, 4, dtype=torch.float64, generator=torch.Generator().manual_seed(4))
    for detach in (True, False):
        z_hat, codes, commit, codebook = rvq_train_forward(z, books, detach)
        assert torch.equal(codes, rvq_encode(z, books)), "HINT: the detach changes gradients, never values."
        assert torch.allclose(z_hat, rvq_decode(codes, books)), "HINT: the sum of level outputs is the decoded latent."
        want = [float(((z - rvq_decode(codes, books, q)) ** 2).mean()) for q in (1, 2, 3)]
        assert [float(c) for c in commit] == pytest.approx(want), "HINT: level q compares its residual with its entry."
        assert [float(c) for c in codebook] == pytest.approx(want), "HINT: same value as commit, other gradient."


def test_which_levels_reach_the_encoder():
    norms = {}
    for detach in (True, False):
        for q in range(3):
            z = torch.randn(20, 4, dtype=torch.float64, generator=torch.Generator().manual_seed(5)).requires_grad_()
            commit = rvq_train_forward(z, random_books(), detach)[2][q]
            grad = torch.autograd.grad(commit, z, allow_unused=True)[0] if commit.requires_grad else None
            norms[detach, q] = 0.0 if grad is None else float(grad.norm())
    assert norms[False, 0] > 0 and norms[False, 1] == norms[False, 2] == 0, \
        f"without detach: {norms}. HINT: derive d r1 / d z with the level output left attached."
    assert all(norms[True, q] > 0 for q in range(3)), f"with detach: {norms}. {HGRAD}"


def test_main_path_and_codebook_gradients():
    books = [b.requires_grad_() for b in random_books()]
    z = torch.randn(20, 4, dtype=torch.float64, generator=torch.Generator().manual_seed(6)).requires_grad_()
    z_hat, _, commit, codebook = rvq_train_forward(z, books, True)
    assert all(g is None or not g.any() for g in torch.autograd.grad(sum(commit), books, retain_graph=True, allow_unused=True)), \
        "HINT: the commitment loss moves the encoder only."
    g = torch.autograd.grad(sum(codebook), [z, *books], retain_graph=True, allow_unused=True)
    assert (g[0] is None or not g[0].any()) and all(b.abs().sum() > 0 for b in g[1:]), \
        "HINT: the codebook loss moves the entries only."
    # Every level output copies its gradient to its residual, and every residual to z.
    assert torch.allclose(torch.autograd.grad(z_hat.sum(), z)[0], torch.full((20, 4), 3.0).double()), \
        "HINT: with detach, each of the three level outputs passes the decoder gradient to z once."


def test_fsq_worked_example():
    d = fsq_digits(T([[0.3, -0.8, 0.1, 2.0]]), [8, 5, 5, 5])
    assert d.tolist() == [[5, 1, 2, 4]], "HINT: even levels need the offset and the shift (Lesson 4.5)."
    assert digits_to_index(d, [8, 5, 5, 5]).tolist() == [893], "HINT: basis [1, 8, 40, 200]."


def test_fsq_index_guided_practice():
    assert digits_to_index(torch.tensor([[6, 0, 4, 1, 2]]), [7, 5, 5, 5, 5]).tolist() == [2071], "HINT: least significant first."
    assert index_to_digits(torch.tensor([859]), [8, 5, 5, 5]).tolist() == [[3, 2, 1, 4]], "HINT: invert the same basis."


@settings(max_examples=30, deadline=None)
@given(st.lists(st.integers(2, 7), min_size=1, max_size=4))
def test_fsq_index_is_a_bijection(levels):
    digits = torch.tensor(list(itertools.product(*[range(n) for n in levels])))
    index = digits_to_index(digits, levels)
    assert sorted(index.tolist()) == list(range(len(digits))), "HINT: every token once, none outside the codebook."
    assert torch.equal(index_to_digits(index, levels), digits), "HINT: round-trip digits and indices."


@pytest.mark.parametrize("levels", [[8], [5], [2], [7], [6]])
def test_fsq_reaches_every_level_and_no_other(levels):
    z = torch.linspace(-20, 20, 4001, dtype=torch.float64)[:, None]
    d = fsq_digits(z, levels)[:, 0]
    assert d.unique().tolist() == list(range(levels[0])), "HINT: extreme inputs must stay inside the level set."
    assert (d.diff() >= 0).all(), "HINT: bounding and rounding keep the order."


def test_fsq_values_and_gradient():
    z = T([[0.3, -0.8, 0.1, 2.0]]).requires_grad_()
    out = fsq(z, [8, 5, 5, 5])
    assert out.tolist()[0] == pytest.approx([0.25, -0.5, 0.0, 1.0]), "HINT: centre the digits, then scale by floor(L/2)."
    out.sum().backward()
    g = z.grad[0]
    assert (g > 0).all(), "HINT: rounding alone has zero gradient."
    assert g[3] < 0.2 * g[2], "HINT: where the bound saturates, its slope is small. The gradient must show that."
