"""Lab B experiment 2: DiT-XL/2 cost table, and Incident GM4.1 on a SIMULATED device.

FLOPs, tokens and score bytes are exact arithmetic. Every second and every memory limit
comes from the assumed constants in sim_device.py. Fix bugged_sampler.py first.

    python experiments/run_simulated_service.py
"""
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from bugged_sampler import generate  # noqa: E402
from cost_model import attention_share, forward_flops, image_flops, score_bytes, tokens  # noqa: E402
from sim_device import OutOfMemory, SimDevice, SimDiT  # noqa: E402

rows, D, L = [], 1152, 28
print("exact arithmetic, DiT-XL (FLOPs, not multiply-accumulates)")
for patch in (2, 4):
    for pixels in (256, 512, 1024):
        N = tokens(pixels, patch=patch)
        row = {"kind": "arithmetic", "patch": patch, "pixels": pixels, "tokens": N, "attention_share": attention_share(N, D),
               "forward_tflop": forward_flops(N, D, L) / 1e12, "score_mib_per_block": score_bytes(N, 16) / 2 ** 20}
        row |= {f"image_tflop_S{s}_g{g}": image_flops(N, D, L, s, g == 2) / 1e12 for s in (50, 250) for g in (1, 2)}
        rows.append(row)
        print(f"  XL/{patch} {pixels:4d} px  N={N:4d}  attention {row['attention_share']:5.1%}  forward "
              f"{row['forward_tflop']:.3f} T  image S=50 g=1 {row['image_tflop_S50_g1']:7.1f} T, S=250 g=2 "
              f"{row['image_tflop_S250_g2']:7.1f} T  scores {row['score_mib_per_block']:.0f} MiB/block")

print("SIMULATED service, guided")
base = {}
for steps in (10, 50, 250):
    for fused in (True, False):
        for pixels in (256, 512, 1024):
            r = generate(SimDevice(), SimDiT(pixels, fused), steps, True)
            row = {"kind": "simulated", "steps": steps, "fused": fused, "pixels": pixels, "denoise_s": r.denoise_s,
                   "decode_s": r.decode_s, "total_s": r.total_s, "decode_share": r.decode_s / r.total_s}
            rows.append(row)
            base[steps, fused, pixels] = r
            print(f"  S={steps:3d} {'fused  ' if fused else 'unfused'} {pixels:4d} px  total {r.total_s:7.2f} s  "
                  f"decode share {row['decode_share']:.1%}")


def largest_batch(pixels, fused):
    images = 0
    while images < 64:
        try:
            generate(SimDevice(), SimDiT(pixels, fused), 1, True, images + 1)
        except OutOfMemory:
            break
        images += 1
    return images


growth = {}
for name, before, after in (("fused at both", True, True), ("falls back to unfused at 1024", True, False)):
    growth[name] = {s: base[s, after, 1024].total_s / base[s, before, 512].total_s for s in (10, 50, 250)}
    print(f"512 to 1024 px, {name}: " + "  ".join(f"S={s}: {v:.2f}x" for s, v in growth[name].items()))
batches = {f"{p} px {'fused' if f else 'unfused'}": largest_batch(p, f) for p in (512, 1024) for f in (True, False)}
print(f"largest guided batch in the assumed memory (search stops at 64): {batches}")
path = labkit.write_run(LAB, "simulated-service", rows, {
    "question": "Which term explains the growth from 512 to 1024 px, and what sets the batch limit?",
    "workload": {"configuration": "DiT-XL shapes on SimDevice; constants in sim_device.py"},
    "aggregated_metrics": {"growth_512_to_1024": growth, "largest_batch": batches},
    "known_limitations": ["all seconds and memory limits are simulated from assumed constants",
                          "decode cost per pixel is assumed, not a VAE measurement"]})
print(f"wrote {len(rows)} rows to {path}")
