"""Optional GPU extension: time DiT-XL shapes with random weights.
# REQUIRES: GPU

The GPU path was not executed by the author. The same script was run on a CPU with
`--device cpu --tiny` to check that it works. Timing only: never decode or report images.

    python experiments/gpu_profile.py                 # 24 GB GPU suggested; smaller ones hit the memory limit earlier
    python experiments/gpu_profile.py --peak 1e14     # your device's peak FLOP/s at this precision
"""
import argparse
import pathlib
import statistics
import sys
import time

import torch

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from cost_model import forward_flops  # noqa: E402
from profiler import fraction_of_peak, measure  # noqa: E402
from sampling import guided_eps  # noqa: E402
from timing_model import TimingDiT  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--device", default="cuda")
ap.add_argument("--tiny", action="store_true")
ap.add_argument("--peak", type=float, default=None)
ap.add_argument("--precision", choices=("float16", "bfloat16", "float32"), default=None)
args = ap.parse_args()
cuda = args.device.startswith("cuda")
precision = args.precision or ("float16" if cuda else "float32")
dtype = getattr(torch, precision)
sync = torch.cuda.synchronize if cuda else (lambda: None)
width, depth, heads = (64, 2, 4) if args.tiny else (1152, 28, 16)
model = TimingDiT(width, depth, heads).to(args.device, dtype).eval()

rows = []
for latent in ((16, 32) if args.tiny else (32, 64, 128)):
    for fused in (True, False):
        for images in (1, 2, 4, 8):
            for guidance in ("off", "batched", "two calls"):
                model.fused = fused
                N = (latent // 2) ** 2
                row = {"tokens": N, "fused": fused, "images": images, "guidance": guidance, "precision": precision}
                try:
                    x = torch.randn(images, 4, latent, latent, device=args.device, dtype=dtype)
                    t = torch.full((images,), 500.0, device=args.device)
                    y = torch.zeros(images, dtype=torch.long, device=args.device)
                    if cuda:
                        torch.cuda.reset_peak_memory_stats()
                    scale = 1.0 if guidance == "off" else 4.0
                    with torch.no_grad():
                        samples = measure(lambda: guided_eps(model, x, t, y, 1000, scale, guidance == "batched"),
                                          time.perf_counter, sync, warmup=3, repeats=10)
                    row |= {"step_s": statistics.median(samples), "samples_s": samples,
                            "peak_bytes": torch.cuda.max_memory_allocated() if cuda else None}
                    flops = images * (1 if guidance == "off" else 2) * forward_flops(N, width, depth)
                    row["flops_per_s"] = flops / row["step_s"]
                    row["fraction_of_peak"] = fraction_of_peak(flops, row["step_s"], args.peak) if args.peak else None
                except torch.cuda.OutOfMemoryError:
                    row["out_of_memory"] = True
                    torch.cuda.empty_cache()
                rows.append(row)
                print({k: v for k, v in row.items() if k != "samples_s"}, flush=True)
path = labkit.write_run(LAB, "gpu-profile", rows, {
    "question": "Does step time on this device follow the FLOP model?",
    "workload": {"configuration": f"random weights, width {width} depth {depth}, device "
                                  f"{torch.cuda.get_device_name() if cuda else 'cpu'}"},
    "confidence": {"method": "median of 10 repeats, raw samples kept", "confidence_level": None, "intervals": {}},
    "known_limitations": ["random weights: timing only", "no VAE decode"]})
print(f"wrote {len(rows)} rows to {path}")
