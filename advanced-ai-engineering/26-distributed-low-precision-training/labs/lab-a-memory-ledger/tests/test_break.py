"""BREAK: activation checkpointing that runs, trains, and saves memory. These stay red until it is right."""
import pytest
import torch

from measure import saved_activation_bytes
from tiny_layer import TinyLayer

torch.set_num_threads(1)
HGRAD = ("HINT: Lesson 26.2: what must the replay share with the first forward pass? Compare the two passes "
         "tensor by tensor, first with dropout = 0 and then with dropout on.")
HSAVE = "HINT: count memory, not tensors: views share storage, and parameters are resident anyway."


def gradients(policy, dropout):
    torch.manual_seed(0)
    layer = TinyLayer(dropout=dropout)
    x = torch.randn(2, 16, 32, requires_grad=True)
    torch.manual_seed(1)
    out = layer(x, policy)
    out.square().mean().backward()
    return out.detach(), [x.grad, *(p.grad for p in layer.parameters())]


@pytest.mark.parametrize("policy", ["selective", "full"])
@pytest.mark.parametrize("dropout", [0.0, 0.2])
def test_policy_does_not_change_the_gradients(policy, dropout):
    out, want = gradients("none", dropout)
    out2, got = gradients(policy, dropout)
    assert torch.equal(out, out2), "HINT: the forward output must not depend on the policy."
    worst = max((g - w).abs().max().item() / w.abs().max().item() for g, w in zip(got, want))
    assert worst < 1e-4, f"{policy}, dropout {dropout}: relative gradient error {worst:.3f}. {HGRAD}"


def test_backward_leaves_the_random_stream_alone():
    def after(policy):
        torch.manual_seed(0)
        x = torch.randn(2, 16, 32, requires_grad=True)
        out = TinyLayer(dropout=0.2)(x, policy)
        torch.rand(5)       # something else draws between forward and backward
        out.sum().backward()
        return torch.rand(3)

    assert torch.equal(after("full"), after("none")), "HINT: the replay must not use up the caller's random numbers."


def test_saved_bytes_counts_storage_once():
    x = torch.ones(10, 10, requires_grad=True)
    w = torch.ones(10, 10, requires_grad=True)
    assert saved_activation_bytes(lambda: x * w) == 800, HSAVE
    assert saved_activation_bytes(lambda: x * w, exclude=[w]) == 400, HSAVE
    assert saved_activation_bytes(lambda: (y := x + 1) * y.view(10, 10)) == 400, HSAVE
    assert saved_activation_bytes(lambda: x + 1) == 0, "HINT: addition keeps nothing for backward."


def test_policies_save_real_memory():
    layer = TinyLayer()
    got = {}
    for s in (16, 128):
        x = torch.randn(1, s, 32, requires_grad=True)
        for policy in ("none", "selective", "full"):
            got[policy, s] = saved_activation_bytes(lambda: layer(x, policy), exclude=list(layer.parameters()))
    assert got["full", 128] == 128 * 32 * 4, "HINT: full recomputation keeps the layer input and nothing else."
    assert got["full", 128] < got["selective", 128] < got["none", 128], HSAVE
    assert got["selective", 128] == 8 * got["selective", 16], "HINT: nothing quadratic in s may survive."
    assert got["none", 128] > 20 * got["none", 16], "HINT: without recomputation the [s, s] tensors are kept."
