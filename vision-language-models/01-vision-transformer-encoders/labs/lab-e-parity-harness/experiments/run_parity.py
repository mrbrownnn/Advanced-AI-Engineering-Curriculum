"""Lab E: gate candidate pipelines against golden runs, in FP32 and in BF16.

24 synthetic uploads, two toy encoders, 13 injected faults. Limits are fixed here, before the run.

    python experiments/run_parity.py
"""
import copy
import pathlib
import sys

import numpy as np
import torch

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB.parent / "_shared"), str(LAB / "fixtures")]
import labkit  # noqa: E402

labkit.use_impl(LAB, "lab-a-pixel-contract")
from harness import compare_stages, first_divergent_stage, gate, missing_features  # noqa: E402
from pipelines import FAULTS, run  # noqa: E402
from scenes import upload_set  # noqa: E402
from tiny_vit import cosine, load  # noqa: E402

DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}
# (max steps, max rho). Images must be identical. After normalization one step in 1% of the elements is allowed in BF16.
# In FP32 rounding reaches most elements, so rho is free and the steps are limited.
LIMITS = {"fp32": {"pixels": (0, 0), "geometry": (0, 0), "normalized": (64, 1)},
          "bf16": {"pixels": (0, 0), "geometry": (0, 0), "normalized": (1, .01)}}
MIN_COSINE = 0.999
uploads = upload_set(seed=0, per_kind=4)
easy = {u.name for u in uploads if u.orientation == 1 and u.trns is None}
rows, summary = [], {}
print("features missing from the full set:", missing_features(uploads),
      "| from the easy set:", missing_features([u for u in uploads if u.name in easy]))
for enc in ("toy-clip", "toy-siglip"):
    for dtype in DTYPES:
        model = copy.deepcopy(load(enc)).to(DTYPES[dtype])
        gold = run(uploads, model, DTYPES[dtype])
        logp = [model.predict(g["pooled"][None]) for g in gold]
        print(f"\n{enc}, {dtype}\n{'fault':29s}{'enters at':11s}{'named':>7s}{'rho':>9s}{'delta_max':>11s}{'steps':>9s}"
              f"{'pooled min':>11s}{'patch':>7s}{'dlogprob':>9s}  gate, all 24 / easy set")
        for fault, truth in FAULTS.items():
            cand = run(uploads, model, DTYPES[dtype], fault)
            reports, cells = {}, []
            for u, c, g, lp in zip(uploads, cand, gold, logp):
                diffs = compare_stages(c, g, DTYPES[dtype])
                cos = float(cosine(c["pooled"], g["pooled"]))
                reports[u.name] = {"diffs": diffs, "cosine": cos}
                stage = first_divergent_stage(diffs)
                drift = float(torch.cat([(a - b).float().abs().flatten() for a, b in zip(model.predict(c["pooled"][None]), lp)]).mean())
                cells.append({"encoder": enc, "dtype": dtype, "fault": fault, "image": u.name, "kind": u.kind, "true_stage": truth,
                              "named_stage": stage, "pooled_cos": cos, "patch_cos": float(cosine(c["patches"], g["patches"]).mean()),
                              "mean_abs_dlogprob": drift, "diffs": diffs})
            rows += cells
            hit = [c for c in cells if c["named_stage"]]
            at = [c["diffs"][truth] for c in hit] if truth else []
            full = gate(reports, LIMITS[dtype], MIN_COSINE)
            subset = gate({k: v for k, v in reports.items() if k in easy}, LIMITS[dtype], MIN_COSINE)
            agg = {"images_changed": len(hit), "named_correctly": sum(c["named_stage"] == truth for c in hit),
                   "rho": float(np.mean([a["rho"] for a in at])) if at else 0.0,
                   "rho_min": min((a["rho"] for a in at), default=0.0), "rho_max": max((a["rho"] for a in at), default=0.0),
                   "delta_max": max((a["delta_max"] for a in at), default=0.0), "steps_max": max((a["steps_max"] for a in at), default=0.0),
                   "pooled_cos_min": min(c["pooled_cos"] for c in cells),
                   "patch_cos": float(np.mean([c["patch_cos"] for c in cells])),
                   "mean_abs_dlogprob": float(np.mean([c["mean_abs_dlogprob"] for c in hit])) if hit else 0.0,
                   "failed_full": len(full), "failed_easy": len(subset)}
            summary[f"{enc} / {dtype} / {fault}"] = agg
            print(f"{fault:29s}{truth or '-':11s}{agg['named_correctly']:4d}/{len(hit):2d}{agg['rho']:9.4f}{agg['delta_max']:11.3g}"
                  f"{agg['steps_max']:9.3g}{agg['pooled_cos_min']:11.4f}{agg['patch_cos']:7.3f}{agg['mean_abs_dlogprob']:9.3f}  "
                  f"{'FAIL' if full else 'pass'} ({len(full)}) / {'FAIL' if subset else 'pass'} ({len(subset)})")

print("\nrho of the 1 px crop shift by kind of image (toy-clip, bf16, at the geometry stage)")
for kind in dict.fromkeys(u.kind for u in uploads):
    v = [r["diffs"]["geometry"]["rho"] for r in rows
         if (r["encoder"], r["dtype"], r["fault"], r["kind"]) == ("toy-clip", "bf16", "crop shifted 1 px", kind)]
    print(f"  {kind:11s} {min(v):.2f} to {max(v):.2f}")
print("wrote", labkit.write_run(LAB, "parity", rows, {
    "question": "Does the harness name the stage of each fault, and do rho and delta_max separate the fault types?",
    "workload": {"configuration": "24 uploads, 2 toy encoders, 14 candidates, FP32 and BF16", "limits": {
        d: {s: list(v) for s, v in x.items()} for d, x in LIMITS.items()}, "min_cosine": MIN_COSINE},
    "aggregated_metrics": summary,
    "known_limitations": ["toy encoders at 56 px", "BF16 arithmetic on CPU; a GPU kernel may round elsewhere",
                          "dlogprob comes from the toy's own three heads, not from a VLM"]}))
