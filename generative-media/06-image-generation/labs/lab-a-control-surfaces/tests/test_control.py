"""Zero convolutions, the trainable copy, and the frozen base."""
import pytest
import torch
from torch import nn

from control import ControlledDenoiser, zero_module
from nets import Denoiser

X = torch.randn(4, 1, 16, 16, generator=torch.Generator().manual_seed(1))
HINTS = (torch.rand(4, 1, 16, 16, generator=torch.Generator().manual_seed(2)) > 0.8).float()
STEP, PROMPT = torch.tensor([10, 200, 600, 990]), torch.tensor([0, 1, 2, 3])


def same(a, b):
    return torch.allclose(a, b, atol=1e-5)               # rounding only


def build():
    torch.manual_seed(0)
    base = Denoiser()
    before = base(X, STEP, PROMPT).detach()
    return base, ControlledDenoiser(base), before


def test_worked_example_zero_convolution():
    layer = zero_module(nn.Linear(1, 1))
    y = layer(torch.tensor([[3.0]]))
    assert y.item() == 0, "HINT: weight and bias both start at zero."
    y.backward(torch.tensor([[0.5]]))
    torch.optim.SGD(layer.parameters(), 0.1).step()
    assert float(layer.weight) == pytest.approx(-0.15) and float(layer.bias) == pytest.approx(-0.05), \
        "HINT: zero is the start value. The layer must still learn."


def test_new_branch_changes_nothing():
    base, net, before = build()
    assert same(net(X, STEP, PROMPT, control=HINTS), before), \
        "HINT: at initialization the controlled model IS the base model."
    assert same(net(X, STEP, PROMPT), before), "HINT: no control map, no branch."


def test_base_is_frozen_and_the_copy_is_separate():
    base, net, before = build()
    assert not any(p.requires_grad for p in net.base.parameters()), "HINT: freeze the base."
    assert all(p.requires_grad for p in net.copy.parameters()), "HINT: copying a frozen layer copies the flag too."
    for a, b in zip(net.copy.parameters(), base.encoder.parameters(), strict=True):
        assert torch.equal(a, b), "HINT: the copy starts from the pretrained weights."
        assert a is not b and a.data_ptr() != b.data_ptr(), "HINT: training the copy must not move the base."


def test_learning_starts_at_the_output_and_moves_inward():
    base, net, before = build()
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, 0.1)
    moved = []
    for _ in range(3):
        opt.zero_grad()
        (net(X, STEP, PROMPT, control=HINTS) - 1).square().mean().backward()
        moved.append({k: any(p.grad is not None and bool(p.grad.abs().sum() > 0) for p in m.parameters())
                      for k, m in (("out", net.zero_out), ("copy", net.copy), ("in", net.zero_in), ("hint", net.hint))})
        opt.step()
    assert moved[0] == {"out": True, "copy": False, "in": False, "hint": False}, \
        f"{moved[0]}. HINT: which gradient passes through a convolution whose weights are zero?"
    assert moved[1] == {"out": True, "copy": True, "in": True, "hint": False}, \
        f"{moved[1]}. HINT: one zero convolution has moved. The other one still blocks what is behind it."
    assert all(moved[2].values()), f"{moved[2]}. HINT: after two updates nothing is blocked."
    assert same(net(X, STEP, PROMPT), before), "HINT: the base must survive the training of the branch."


def test_control_scale():
    base, net, before = build()
    with torch.no_grad():
        for z in net.zero_out:
            z.weight.normal_(0, 0.1)
        net.zero_in.weight.normal_(0, 0.1)
    assert same(net(X, STEP, PROMPT, control=HINTS, control_scale=0.0), before), \
        "HINT: scale 0 recovers the base model."
    seen = {}
    handle = net.base.register_forward_pre_hook(
        lambda m, a, k: seen.setdefault("r", []).append(k["residuals"]), with_kwargs=True)
    net(X, STEP, PROMPT, control=HINTS, control_scale=1.0)
    net(X, STEP, PROMPT, control=HINTS, control_scale=0.5)
    handle.remove()
    for full, half in zip(*seen["r"], strict=True):
        assert torch.allclose(full / 2, half), "HINT: the scale multiplies the added term, not the hint."
    other = net(X, STEP, PROMPT, control=1 - HINTS)
    assert not torch.allclose(other, net(X, STEP, PROMPT, control=HINTS)), "HINT: the map must reach the copy."
