import torch
from torch import nn

from memory import (flop_ratio, full_finetune_bytes, inventory, lora_bytes, lora_param_count, qlora_bytes,
                    trainable_bytes)

# Lesson 19.3 synthetic decoder, one layer: q, k, v, o, gate, up, down as (d_out, d_in)
SHAPES = [(4096, 4096), (1024, 4096), (1024, 4096), (4096, 4096), (14336, 4096), (14336, 4096), (4096, 14336)]
PSI = 8 * 10**9


def test_lora_counts():
    assert lora_param_count(SHAPES, 16) == 1_310_720, "HINT: A has r*d_in entries and B has d_out*r."
    assert lora_param_count(SHAPES * 32, 16) == 41_943_040, "HINT: 32 layers."
    assert lora_param_count([SHAPES[0], SHAPES[2]] * 32, 16) == 6_815_744, "HINT: default targets are q and v only."
    assert abs(flop_ratio(SHAPES, 16) - 0.0060096) < 1e-6, \
        "HINT: divide the sums. The mean of per-layer ratios is a different number."


def test_state_bytes_worked_numbers():
    assert full_finetune_bytes(PSI) == 128 * 10**9, "HINT: 2 + 2 + 12 bytes per parameter."
    assert lora_bytes(PSI, 41_943_040) == 16 * 10**9 + 671_088_640, "HINT: the frozen base pays for weights only."
    assert qlora_bytes(PSI, 41_943_040) == 4 * 10**9 + 671_088_640, "HINT: 4 bits is half a byte."
    assert qlora_bytes(1000, 10, constants=60, psi_16bit=100) == 500 + 60 + 200 + 160, \
        "HINT: constants are bytes already. Layers kept in 16 bits cost 2 bytes per parameter."
    assert trainable_bytes(10, weight=2, grad=2, master=0, moments=4) == 80, "HINT: SGD with momentum has one moment."


def model_and_optimizer():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(8, 4, bias=False, dtype=torch.bfloat16), nn.Linear(4, 2, bias=False))
    model[0].requires_grad_(False)
    model.register_buffer("table", torch.zeros(6, dtype=torch.uint8))
    return model, torch.optim.Adam(model[1].parameters())


def test_inventory_before_and_after_the_first_step():
    model, opt = model_and_optimizer()
    static = {"frozen:bfloat16": 64, "frozen:uint8": 6, "trainable:float32": 32}
    assert inventory(model, opt) == static, "HINT: no gradients and no moments exist yet. Did you count buffers?"
    model[1](model[0](torch.ones(1, 8, dtype=torch.bfloat16)).float()).sum().backward()
    opt.step()
    after = inventory(model, opt)
    assert after.pop("optimizer:float32") in (64, 68), \
        "HINT: Adam allocates two moments per trained parameter at the first step (and a 4-byte step counter)."
    assert after == {**static, "grad:float32": 32}, "HINT: only trained parameters have gradients."


def test_inventory_counts_shared_storage_once():
    model = nn.ModuleList([nn.Linear(4, 4, bias=False), nn.Linear(4, 4, bias=False)])
    model[1].weight = nn.Parameter(model[0].weight.detach())     # new Parameter, same storage
    assert inventory(model, torch.optim.Adam(model.parameters())) == {"trainable:float32": 64}, \
        "HINT: two Parameter objects can point at the same bytes."
