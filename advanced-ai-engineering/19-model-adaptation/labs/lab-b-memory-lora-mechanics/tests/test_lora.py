import pytest
import torch
from torch import nn

import toylm
from lora import LoRALinear, apply_lora, lora_scaling
from lowbit import FourBitLinear


def layer(d_in=12, d_out=20, r=4, alpha=8, seed=0, dtype=torch.float32, trained=True, **kw):
    torch.manual_seed(seed)
    base = nn.Linear(d_in, d_out, bias=False).to(dtype)
    lora = LoRALinear(base, r, alpha, **kw)
    if trained:
        with torch.no_grad():
            lora.lora_B.normal_(0, 0.1)
    return lora, torch.randn(5, d_in, dtype=dtype)


def test_scaling_worked_numbers():
    got = [lora_scaling(32, 16), lora_scaling(32, 64), lora_scaling(32, 64, rslora=True), lora_scaling(128, 64)]
    assert got == [2, 0.5, 4, 2], f"{got}. HINT: Lesson 19.3, Scaling. What divides alpha in each rule?"
    with pytest.raises(ValueError):
        lora_scaling(8, 0)


def test_forward_by_hand():
    lora, _ = layer(d_in=2, d_out=2, r=1, alpha=3)
    with torch.no_grad():
        lora.base.weight.copy_(torch.tensor([[1., 0.], [0., 1.]]))
        lora.lora_A.copy_(torch.tensor([[1., 2.]]))
        lora.lora_B.copy_(torch.tensor([[1.], [0.]]))
    # A x = 1*1 + 2*1 = 3, B(Ax) = [3, 0], s = 3
    assert lora(torch.tensor([[1., 1.]])).tolist() == [[10., 1.]], \
        "HINT: y = Wx + s B(Ax). Check the shapes of A and B and where s enters."


def test_starts_exactly_at_the_base_and_can_still_learn():
    lora, x = layer(trained=False)
    assert torch.equal(lora(x), lora.base(x)), "HINT: the adapted layer must equal the base before training."
    assert lora.lora_A.abs().sum() > 0, "HINT: if A and B are both zero, what is the gradient of each?"
    lora(x).square().sum().backward()
    assert lora.lora_B.grad.abs().sum() > 0, "HINT: B must receive a gradient at step 0."
    assert lora.base.weight.grad is None and not lora.base.weight.requires_grad, "HINT: the base is frozen."


def test_gradients_follow_the_chain_rule():
    lora, x = layer()
    lora(x).sum().backward()
    ones = torch.ones(5, 20)
    assert torch.allclose(lora.lora_B.grad, lora.scaling * ones.T @ (x @ lora.lora_A.T), atol=1e-4), \
        "HINT: dL/dB = s (dL/dy)^T (Ax). Is anything detached, or the scale missing?"


def test_wide_layer_does_not_build_the_full_matrix():
    lora = LoRALinear(nn.Linear(1500, 1500, bias=False), 2, 2)
    sizes = []

    class Watch(torch.overrides.TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            if isinstance(out, torch.Tensor):
                sizes.append(out.numel())
            return out

    with Watch(), torch.no_grad():
        lora(torch.randn(1, 1500))
    assert max(sizes) < 1_000_000, "HINT: B(Ax) costs 2r(d_in + d_out). (BA)x costs far more. Which one did you write?"


@pytest.mark.parametrize("rslora", [False, True])
def test_merge_parity_in_fp32(rslora):
    lora, x = layer(rslora=rslora)
    before, weight = lora(x), lora.base.weight.clone()
    assert torch.allclose(lora.delta_weight(), lora.scaling * lora.lora_B @ lora.lora_A), "HINT: the scale belongs to the delta."
    lora.merge()
    assert lora.merged and not torch.equal(lora.base.weight, weight), "HINT: merge changes the base weight."
    assert torch.allclose(lora(x), before, atol=1e-5), \
        "HINT: after a merge the base output already contains the update. Is it applied twice?"
    lora.merge()
    assert torch.allclose(lora(x), before, atol=1e-5), "HINT: merging a merged adapter must do nothing."
    lora.unmerge()
    assert not lora.merged and torch.allclose(lora.base.weight, weight, atol=1e-6), "HINT: unmerge mirrors merge."
    lora.unmerge()
    assert torch.allclose(lora.base.weight, weight, atol=1e-6), "HINT: unmerging twice must do nothing."


def test_bf16_base_keeps_an_fp32_adapter():
    lora, x = layer(dtype=torch.bfloat16)
    assert lora.lora_A.dtype == lora.lora_B.dtype == torch.float32, "HINT: small updates need fp32 state."
    y = lora(x)
    assert y.dtype == torch.bfloat16, "HINT: the output has the dtype of the base output."
    want = (lora.base.weight.float() + lora.delta_weight()).to(torch.bfloat16)
    lora.merge()
    assert lora.base.weight.dtype == torch.bfloat16 and torch.equal(lora.base.weight, want), \
        "HINT: add in fp32 and round once. Rounding the delta first loses more."


def test_quantized_base_trains_but_does_not_merge():
    torch.manual_seed(0)
    lora = LoRALinear(FourBitLinear(nn.Linear(16, 8, bias=False)), 2, 4)
    lora(torch.randn(3, 16)).sum().backward()
    assert lora.lora_B.grad.abs().sum() > 0, "HINT: gradients flow through the frozen base into B."
    with pytest.raises(TypeError):
        lora.merge()


def test_apply_lora_resolves_targets():
    model = toylm.TinyLM(d=16, ffn=32)
    names = apply_lora(model, ["q_proj", "v_proj"], 2, 4)
    assert names == ["blocks.0.q_proj", "blocks.0.v_proj", "blocks.1.q_proj", "blocks.1.v_proj"], \
        f"{names}. HINT: match the last part of the dotted name."
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trainable == {f"{n}.lora_{m}" for n in names for m in "AB"}, \
        "HINT: freeze everything else, also norms, embeddings, and lm_head."
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 4 * 2 * 32, "HINT: r(d_in + d_out) per layer."


def test_apply_lora_refuses_a_silent_miss():
    for targets in (["q_proj", "query"], ["proj"]):
        with pytest.raises(ValueError):
            apply_lora(toylm.TinyLM(d=16, ffn=32), targets, 2, 4)


def test_apply_lora_matches_whole_names():
    model = nn.ModuleDict({"q_proj": nn.Linear(4, 4, bias=False), "old_q_proj": nn.Linear(4, 4, bias=False)})
    assert apply_lora(model, ["q_proj"], 2, 4) == ["q_proj"], "HINT: `old_q_proj` contains the target but is another layer."


def test_whole_model_merge_parity_after_training():
    model = toylm.TinyLM(d=16, ffn=32)
    apply_lora(model, toylm.ALL_LINEAR, 2, 4)
    toylm.fit(model, [([1, 3, i, 4], [i + 1, 2]) for i in range(20, 52)], epochs=5, lr=1e-2)
    ids = torch.randint(0, 100, (4, 12), generator=torch.Generator().manual_seed(0))
    before = model(ids)
    for m in model.modules():
        if isinstance(m, LoRALinear):
            m.merge()
    assert torch.allclose(model(ids), before, atol=1e-4), "HINT: check merge parity layer by layer."
