"""Lab A experiment 1: hand counts against the model and the profiler, over a grid of configurations.

    python experiments/run_accounting.py
"""
import itertools
import pathlib
import sys
import time

import torch

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from accounting import (example_inputs, full_flops, model_params, profile_flops, relative_error,  # noqa: E402
                        simple_flops)
from dit import Config, TinyDiT  # noqa: E402

torch.set_num_threads(1)
LIMIT = 0.05      # the 5% of the pre-registered hypothesis


def row(cfg, device):
    with torch.device(device):
        model = TinyDiT(cfg)
    inputs = example_inputs(cfg, device)
    measured = profile_flops(model, *inputs)
    simple, params = simple_flops(cfg), sum(p.numel() for p in model.parameters())
    out = {"latent": cfg.latent, "patch": cfg.patch, "width": cfg.width, "depth": cfg.depth, "tokens": cfg.tokens,
           "device": device, "params_model": params, "params_by_hand": model_params(cfg, True),
           "flops_profiler": measured, "flops_simple": simple, "flops_full": full_flops(cfg),
           "simple_error": relative_error(simple, measured), "full_error": relative_error(full_flops(cfg), measured),
           "simple_error_if_profiler_counts_macs": relative_error(simple, measured / 2)}
    if device == "cpu":
        h = torch.randn(1, cfg.tokens, cfg.width)
        c = torch.randn(1, cfg.width)
        with torch.no_grad():
            out["identity_error"] = max((b(h, c) - h).abs().max().item() for b in model.blocks)
            samples = []
            for _ in range(5):
                start = time.perf_counter()
                model(*inputs)
                samples.append(time.perf_counter() - start)
        out["cpu_forward_ms_illustrative"] = 1000 * min(samples)
    return out


rows = [row(Config(latent=s, patch=p, width=d, depth=L), "cpu")
        for s, p, d, L in itertools.product((8, 16, 32), (2, 4, 8), (32, 64, 128), (1, 4))]
real = [row(Config(latent=s, patch=p, width=1152, depth=28, heads=16), "meta") for s, p in ((32, 2), (64, 2), (32, 4), (32, 8))]

by_tokens = {}
for r in rows:
    by_tokens.setdefault(r["tokens"], []).append(r["simple_error"])
print("Lesson formula against the profiler, tiny models:")
for n, e in sorted(by_tokens.items()):
    print(f"  N={n:4d}  error {min(e):+.1%} to {max(e):+.1%}  within 5%: {sum(abs(x) <= LIMIT for x in e)}/{len(e)}")
print("DiT-XL shapes, counted on the meta device (no weights, nothing computed):")
for r in real:
    print(f"  latent {r['latent']} p={r['patch']} N={r['tokens']:4d}  params {r['params_model']:,}  profiler "
          f"{r['flops_profiler'] / 2e9:.2f} GMAC  formula {r['flops_simple'] / 2e9:.2f} GMAC ({r['simple_error']:+.2%})")
summary = {"params_exact": all(r["params_model"] == r["params_by_hand"] for r in rows + real),
           "full_flops_exact": all(r["full_error"] == 0 for r in rows + real),
           "simple_within_5pct": f"{sum(abs(r['simple_error']) <= LIMIT for r in rows)}/{len(rows)}",
           "simple_error_by_tokens": {n: [min(e), max(e)] for n, e in sorted(by_tokens.items())},
           "max_identity_error": max(r["identity_error"] for r in rows)}
print({k: v for k, v in summary.items() if k != "simple_error_by_tokens"})
path = labkit.write_run(LAB, "accounting", rows + real, {
    "question": "Do hand counts match the model exactly and the profiler within 5%?",
    "workload": {"configuration": "TinyDiT over latent, patch, width, depth; DiT-XL shapes on the meta device"},
    "aggregated_metrics": summary,
    "known_limitations": ["matrix products only", "CPU times are illustrative, best of 5, on a shared machine"]})
print(f"wrote {len(rows + real)} rows to {path}")
