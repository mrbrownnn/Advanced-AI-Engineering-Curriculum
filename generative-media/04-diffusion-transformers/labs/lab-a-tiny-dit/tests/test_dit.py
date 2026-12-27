"""Lesson GM4.2: adaLN-Zero."""
import torch

from dit import Config, DiTBlock, TinyDiT, modulate

CFG = Config(width=64, depth=2)


def data(batch=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(batch, CFG.channels, 8, 8, generator=g), torch.randint(1000, (batch,), generator=g),
            torch.randint(1000, (batch,), generator=g))


def model():
    torch.manual_seed(0)
    return TinyDiT(CFG)


def test_modulate_is_per_sample_and_per_channel():
    x = torch.ones(2, 2, 3)      # batch == tokens, so a wrong broadcast axis gives no shape error
    out = modulate(x, torch.tensor([[0., 0, 0], [5, 5, 5]]), torch.tensor([[1., 2, 3], [0, 0, 0]]))
    want = torch.tensor([[[2., 3, 4]] * 2, [[6., 6, 6]] * 2])
    assert torch.equal(out, want), "HINT: zero scale must leave x unchanged; one vector serves all tokens of a sample."


def test_every_block_is_exactly_the_identity_at_initialization():
    m, g = model(), torch.Generator().manual_seed(1)
    h, c = torch.randn(3, 16, 64, generator=g), 10 * torch.randn(3, 64, generator=g)
    for block in m.blocks:
        assert torch.equal(block(h, c), h), "HINT: print the six slices of adaLN(c). All must be exactly zero, for any c."


def test_model_output_starts_at_zero_and_other_weights_do_not():
    m = model()
    assert torch.count_nonzero(m(*data())) == 0, "HINT: the final linear layer also starts at zero."
    assert all(b.attn.qkv.weight.abs().sum() > 0 and b.mlp.fc1.weight.abs().sum() > 0 for b in m.blocks), \
        "HINT: only the conditioning layers and the output layer start at zero."


def set_slices(block, **values):
    """Write constants into the bias of adaLN: shift1, scale1, gate1, shift2, scale2, gate2."""
    names, d = ["shift1", "scale1", "gate1", "shift2", "scale2", "gate2"], CFG.width
    with torch.no_grad():
        for name, v in values.items():
            i = names.index(name)
            block.adaLN[-1].bias[i * d:(i + 1) * d] = v


def test_each_gate_opens_its_own_branch():
    g = torch.Generator().manual_seed(2)
    h, c = torch.randn(2, 16, 64, generator=g), torch.randn(2, 64, generator=g)
    for gate, other in (("gate1", "mlp"), ("gate2", "attn")):
        block = model().blocks[0]
        set_slices(block, **{gate: 1.0})
        before = block(h, c)
        assert not torch.equal(before, h), f"HINT: {gate} = 1 must open a branch. Check the order of the six slices."
        with torch.no_grad():
            getattr(block, other).proj.weight.mul_(3)
        assert torch.equal(block(h, c), before), f"HINT: {gate} must not open the {other} branch."


def test_shift_and_scale_act_after_the_norm():
    g = torch.Generator().manual_seed(3)
    h, c = torch.randn(2, 16, 64, generator=g), torch.randn(2, 64, generator=g)
    for branch, i in (("attn", 1), ("mlp", 2)):
        block, seen = model().blocks[0], []
        getattr(block, branch).register_forward_pre_hook(lambda _, args: seen.append(args[0].detach()))
        set_slices(block, **{f"shift{i}": 0.5, f"scale{i}": 1.0})
        block(h, c)
        assert abs(seen[0].mean().item() - 0.5) < 1e-4 and abs(seen[0].std().item() - 2.0) < 0.02, \
            "HINT: the layer norm gives mean 0 and std 1. Then multiply by 1 + scale, then add shift."


def test_gate_is_not_part_of_the_skip_path():
    g = torch.Generator().manual_seed(4)
    h, c = torch.randn(2, 16, 64, generator=g), torch.randn(2, 64, generator=g)
    block, out = model().blocks[0], []
    block.attn.register_forward_hook(lambda _, __, o: out.append(o.detach()))
    set_slices(block, gate1=0.25)
    assert torch.allclose(block(h, c), h + 0.25 * out[0], atol=1e-6), \
        "HINT: the gate multiplies the branch output only, not the residual stream."


def test_condition_reaches_the_tokens_after_the_gates_move():
    block = model().blocks[0]
    g = torch.Generator().manual_seed(5)
    with torch.no_grad():
        block.adaLN[-1].weight.normal_(0, 0.02, generator=g)
    h = torch.randn(1, 16, 64, generator=g).expand(2, -1, -1)
    out = block(h, torch.randn(2, 64, generator=g))
    assert (out[0] - out[1]).abs().max() > 1e-4, "HINT: same tokens and different c must now give different outputs."


def test_block_is_a_single_module_call_per_branch():
    block, calls = DiTBlock(64, 4), []
    for name in ("norm1", "attn", "norm2", "mlp", "adaLN"):
        getattr(block, name).register_forward_hook(lambda *_, n=name: calls.append(n))
    block(torch.randn(1, 4, 64), torch.randn(1, 64))
    assert sorted(calls) == ["adaLN", "attn", "mlp", "norm1", "norm2"], \
        "HINT: each layer of the block runs once per forward; adaLN runs once per sample, not once per token."
