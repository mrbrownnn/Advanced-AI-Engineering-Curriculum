"""Lab B experiment 1: predicted state bytes, the inventory after one step, and the peak.

Bytes are measured on real tensors on the CPU. The model is a toy (about 100,000
parameters), so only the structure transfers to a large model, not the shares.

    python experiments/run_memory.py
"""
import pathlib
import statistics
import sys
import time

import torch
import torch.nn.functional as F

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402
import toylm  # noqa: E402

labkit.use_impl(LAB)
from lora import apply_lora  # noqa: E402
from lowbit import FourBitLinear, PeakMeter, quantize_blocks  # noqa: E402
from memory import inventory, lora_bytes, qlora_bytes, trainable_bytes  # noqa: E402

RANK, ALPHA, BATCH = 4, 8, 8


def build(method):
    model = toylm.load_base()
    psi = sum(p.numel() for p in model.parameters())
    if method == "full":                       # pure fp32: 4 + 4 + 0 + 8 bytes, not the ZeRO breakdown
        return model, psi, trainable_bytes(psi, weight=4, grad=4, master=0, moments=8)
    model.to(torch.bfloat16)
    if method == "qlora":
        quantize_blocks(model)
    apply_lora(model, toylm.ALL_LINEAR, RANK, ALPHA)
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if method == "lora":
        return model, n, lora_bytes(psi, n)
    small = [m for m in model.modules() if isinstance(m, FourBitLinear)]
    n4 = sum(m.in_features * m.out_features for m in small)
    constants = sum(m.scale.numel() * 4 for m in small)
    return model, n, qlora_bytes(n4, n, constants=constants, psi_16bit=psi - n4)


def step(model, opt, ids):
    loss = F.cross_entropy(model(ids)[:, :-1].float().flatten(0, 1), ids[:, 1:].flatten())
    loss.backward()
    opt.step()


rows = []
for method in ("full", "lora", "qlora"):
    for length in (16, 64):
        for checkpointing in (False, True):
            torch.manual_seed(0)
            model, trained, predicted = build(method)
            model.checkpointing = checkpointing
            opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-4)
            ids = torch.randint(5, toylm.VOCAB, (BATCH, length))
            before = sum(inventory(model, opt).values())
            step(model, opt, ids)
            states = inventory(model, opt)
            opt.zero_grad(set_to_none=False)
            held = sum(states.values())
            with PeakMeter() as meter:         # second step: every state tensor already exists
                meter.ignore([*model.parameters(), *model.buffers(), *(p.grad for p in model.parameters() if p.grad is not None),
                              *(t for s in opt.state.values() for t in s.values())])
                step(model, opt, ids)
            times = []
            for _ in range(5):
                start = time.perf_counter()
                step(model, opt, ids)
                times.append(1e3 * (time.perf_counter() - start))
            row = {"method": method, "length": length, "checkpointing": checkpointing, "trainable_params": trained,
                   "predicted_state_bytes": predicted, "measured_state_bytes": held, "by_dtype": states,
                   "state_bytes_before_first_step": before, "error": held / predicted - 1,
                   "extra_peak_bytes": meter.peak, "step_ms_median": statistics.median(times)}
            rows.append(row)
            print(f"{method:5s} T={length:2d} ckpt={checkpointing!s:5s} trained {trained:6d}  states predicted {predicted:8d} "
                  f"measured {held:8d} ({row['error']:+.2%}; before step 1 {before / predicted - 1:+.0%})  "
                  f"activations+workspace {meter.peak:8d}  {row['step_ms_median']:.1f} ms")
path = labkit.write_run(LAB, "memory", rows, {
    "question": "Do the Lesson 19.2 formulas predict the state inventory within 10%, and what is left over?",
    "workload": {"configuration": f"toy decoder, batch {BATCH}, LoRA r={RANK} on all linear layers"},
    "aggregated_metrics": {"max_abs_error": max(abs(r["error"]) for r in rows)},
    "known_limitations": ["CPU tensors: no caching allocator, so no reserved memory",
                          "uniform 4-bit format, not NF4", "step times depend on this machine and its load"]})
print(f"wrote {len(rows)} rows to {path}")
