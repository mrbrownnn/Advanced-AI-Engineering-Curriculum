"""KL terms, free bits, and transforms against the worked examples of WM2.2 and WM2.3."""
import pytest
import torch

from losses import categorical_kl, kl_losses, symexp, symlog, two_hot

Q, P = torch.tensor([[0.7, 0.2, 0.1]]), torch.tensor([[0.5, 0.3, 0.2]])
HFREE = "HINT: free bits clip the KL of one step after summing over variables, and before any mean."
HSIDE = "HINT: dyn moves the prior only, rep moves the posterior only."


def grads(post, prior, free):
    a, b = post.clone().requires_grad_(), prior.clone().requires_grad_()
    dyn, rep = kl_losses(a, b, free)
    out = []
    for loss in (dyn, rep):
        g = torch.autograd.grad(loss, (a, b), allow_unused=True, retain_graph=True) if loss.requires_grad else (None, None)
        out.append([0.0 if x is None else float(x.abs().sum()) for x in g])
    return dyn.item(), rep.item(), out


def test_kl_worked_example():
    assert float(categorical_kl(Q, P)) == pytest.approx(0.08512, abs=1e-5), "HINT: the posterior goes first."
    many = categorical_kl(Q.expand(5, 32, 3), P.expand(5, 32, 3))
    assert many.shape == (5,) and float(many[0]) == pytest.approx(32 * 0.08512, abs=1e-3), \
        "HINT: independent variables: their KLs add up."


def test_each_term_trains_one_side():
    post, prior = Q.expand(4, 32, 3), P.expand(4, 32, 3)
    dyn, rep, ((d_post, d_prior), (r_post, r_prior)) = grads(post, prior, 1.0)
    assert dyn == pytest.approx(rep) and dyn == pytest.approx(2.7238, abs=1e-3), HFREE
    assert d_prior > 0 and r_post > 0, HFREE + " 32 variables of 0.085 nats are above 1 nat."
    assert d_post == 0 and r_prior == 0, HSIDE


def test_free_bits_block_the_gradient():
    dyn, rep, g = grads(Q[None], P[None], 1.0)
    assert dyn == rep == 1.0 and sum(map(sum, g)) == 0, HFREE
    dyn, _, g = grads(Q[None], P[None], 0.0)
    assert dyn == pytest.approx(0.08512, abs=1e-5) and g[0][1] > 0, "HINT: free_nats = 0 must switch free bits off."


def test_free_bits_act_per_step():
    post = torch.stack([Q.expand(32, 3), P.expand(32, 3)])       # one step with KL 2.72, one with KL 0
    dyn, _ = kl_losses(post, P.expand(2, 32, 3), 1.0)
    assert float(dyn) == pytest.approx((2.7238 + 1) / 2, abs=1e-3), HFREE


def test_symlog():
    x = torch.tensor([1000.0, 1.0, 0.0, -1000.0])
    assert symlog(x).tolist() == pytest.approx([6.9088, 0.6931, 0, -6.9088], abs=1e-4), "HINT: ln(1 + |x|), with the sign."
    y = torch.tensor([-37.5, 0.01, 5000.0])
    assert torch.allclose(symexp(symlog(y)), y, rtol=1e-4), "HINT: symexp undoes symlog on both signs."


def test_two_hot():
    w = two_hot(torch.tensor([2.3]), torch.arange(5.0))
    assert w[0].tolist() == pytest.approx([0, 0, 0.7, 0.3, 0]), "HINT: 2.3 is closer to bin 2."
    bins = symexp(torch.linspace(-5, 5, 21))
    y = torch.tensor([[-100.0, -3.3, 0.0], [0.2, 77.0, 147.0]])
    w = two_hot(y, bins)
    assert w.shape == (2, 3, 21) and torch.allclose(w @ bins, y, atol=1e-3, rtol=1e-4), \
        "HINT: the weighted mean of the bins must return y, also with uneven bins."
    assert ((w > 0).sum(-1) <= 2).all() and torch.allclose(w.sum(-1), torch.ones(2, 3)), "HINT: at most two bins."
    ends = two_hot(torch.tensor([-1e6, bins[-1].item(), 1e6]), bins)
    assert ends[0, 0] == 1 and ends[1, -1] == 1 and ends[2, -1] == 1, "HINT: clamp to the end bins."
