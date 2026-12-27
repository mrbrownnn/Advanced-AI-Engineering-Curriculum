"""Lab B experiment 1: REAL timings of a small random-weight DiT on your CPU against the FLOP model.

These numbers describe this CPU and this 64-wide model, never a GPU. Close other programs first.

    python experiments/run_cpu_profile.py        # about 10 s
"""
import pathlib
import sys
import time

import torch

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from cost_model import attention_share, forward_flops, tokens_at_share  # noqa: E402
from profiler import local_exponents, measure, vae_share  # noqa: E402
from sampling import guided_eps  # noqa: E402
from timing_model import TimingDiT, ToyDecoder  # noqa: E402

torch.set_num_threads(1)
torch.manual_seed(0)
WIDTH, DEPTH, NULL = 64, 2, 1000
LATENTS = (16, 32, 48, 64, 96)
model, decoder = TimingDiT(WIDTH, DEPTH).eval(), ToyDecoder().eval()
rows = []


def timed(label, fn, repeats=15, **fields):
    with torch.no_grad():
        samples = measure(fn, time.perf_counter, lambda: None, warmup=2, repeats=repeats)   # CPU calls block
    rows.extend({"what": label, "repeat": i, "seconds": s, **fields} for i, s in enumerate(samples))
    return min(samples)      # other programs can only add time


def inputs(latent, batch=1):
    return torch.randn(batch, 4, latent, latent), torch.full((batch,), 500.0), torch.zeros(batch, dtype=torch.long)


print(f"width {WIDTH}: attention reaches a third of block FLOPs at N = {tokens_at_share(1 / 3, WIDTH):.0f}")
grid, step, unfused, decode = [(s // 2) ** 2 for s in LATENTS], [], [], []
for latent, N in zip(LATENTS, grid):
    x = inputs(latent)
    model.fused = True
    step.append(timed("fused step", lambda: model(*x), N=N))
    model.fused = False
    unfused.append(timed("unfused step", lambda: model(*x), N=N))
    model.fused = True
    decode.append(timed("toy decode", lambda: decoder(x[0]), N=N))
flops = [forward_flops(N, WIDTH, DEPTH) for N in grid]
predicted, observed, slow = (local_exponents(grid, v) for v in (flops, step, unfused))
for i, N in enumerate(grid):
    slope = f"  slope: FLOPs {predicted[i - 1]:.2f}, fused {observed[i - 1]:.2f}, unfused {slow[i - 1]:.2f}" if i else ""
    print(f"N={N:4d} attention {attention_share(N, WIDTH):.0%}  fused {1e3 * step[i]:7.2f} ms  unfused "
          f"{1e3 * unfused[i]:7.2f} ms  {flops[i] / step[i] / 1e9:5.1f} GFLOP/s{slope}")

shares = {f"N={N}, S x g = {k}": vae_share(s, k, v) for N, s, v in zip(grid, step, decode) for k in (1, 10, 100)}
print("toy decoder share of image time:")
for k in (1, 10, 100):
    print(f"  S x g = {k:3d}: " + "  ".join(f"N={N} {shares[f'N={N}, S x g = {k}']:.1%}" for N in grid))


def sample(latent, steps, scale, batched, images=1):
    x, t, y = inputs(latent, images)
    for _ in range(steps):
        x = x - 0.01 * guided_eps(model, x, t, y, NULL, scale, batched)


loops = {}
for steps, scale, batched in ((5, 1.0, True), (10, 1.0, True), (20, 1.0, True), (10, 4.0, True), (10, 4.0, False)):
    name = f"S={steps} g={1 if scale == 1 else 2}" + ("" if scale == 1 else " batched" if batched else " two calls")
    loops[name] = timed("loop", lambda: sample(32, steps, scale, batched), 10, config=name)
base = loops["S=10 g=1"]
print("sampling loops at N=256, relative to S=10 g=1: " + "  ".join(f"{k}: {v / base:.2f}" for k, v in loops.items()))

path = labkit.write_run(LAB, "cpu-profile", rows, {
    "question": "Does measured time follow S x g and the FLOP model's growth in N on this CPU?",
    "workload": {"configuration": f"TimingDiT width {WIDTH} depth {DEPTH}, random weights, one thread, batch 1"},
    "aggregated_metrics": {"tokens": grid, "fused_s": step, "unfused_s": unfused, "toy_decode_s": decode,
                           "slope_flops": predicted, "slope_fused": observed, "slope_unfused": slow,
                           "toy_decoder_share": shares, "loops_s": loops},
    "confidence": {"method": "minimum of 10 or 15 repeats, raw samples kept", "confidence_level": None, "intervals": {}},
    "known_limitations": ["CPU timing of a tiny model; does not predict a GPU", "the toy decoder is not a VAE",
                          "other programs on the machine add noise"]})
print(f"wrote {len(rows)} rows to {path}")
