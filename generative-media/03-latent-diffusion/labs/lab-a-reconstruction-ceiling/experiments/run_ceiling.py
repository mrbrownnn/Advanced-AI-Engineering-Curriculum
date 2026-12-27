"""Lab A experiment 1: what does the round trip lose, where, and is the loss in the encoder?

    python experiments/run_ceiling.py [--need-db 26]
"""
import argparse
import pathlib
import statistics as st
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402
import torch  # noqa: E402

labkit.use_impl(LAB)
import toy_vae  # noqa: E402
from latent import element_ratio, latent_shape  # noqa: E402
from measure import diagnose, optimize_latent, psnr  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--need-db", type=float, default=26.0, help="crop PSNR you call usable; choose it before you run")
ap.add_argument("--images", type=int, default=12)
ap.add_argument("--steps", type=int, default=150, help="latent search steps")
args = ap.parse_args()

vae, rows, table = toy_vae.load(), [], {}
print(f"rho = {element_ratio(toy_vae.F, toy_vae.C):.0f}; medians over {args.images} images per cell; dB")
print("kind     side     latent   full   crop best z  std z std z*  diagnosis (counts)")
for scale in (1, 2):
    for kind in toy_vae.KINDS:
        x, boxes = toy_vae.images(kind, args.images, seed=7, scale=scale)
        z0 = vae.encode(x)
        best = optimize_latent(vae.decode, x, z0, boxes, steps=args.steps)
        trip, tuned = toy_vae.to_image(vae.decode(z0)), toy_vae.to_image(vae.decode(best))
        cell = []
        for i, box in enumerate(boxes):
            crop, top = psnr(x[i], trip[i], box), psnr(x[i], tuned[i], box)
            cell.append({"kind": kind, "side": 64 * scale, "image": i, "full_db": psnr(x[i], trip[i]), "crop_db": crop,
                         "best_latent_crop_db": top, "latent_std": float(z0[i].std()),
                         "best_latent_std": float(best[i].std()), "diagnosis": diagnose(crop, top, args.need_db)})
        rows += cell
        med = {k: st.median(r[k] for r in cell) for k in
               ("full_db", "crop_db", "best_latent_crop_db", "latent_std", "best_latent_std")}
        counts = {d: sum(r["diagnosis"] == d for r in cell) for d in ("ok", "encoder loss", "decoder range suspected")}
        table[f"{kind}, {64 * scale}"] = {**med, "diagnosis": counts}
        shape = "x".join(map(str, latent_shape(64 * scale, 64 * scale, toy_vae.F, toy_vae.C)))
        print(f"{kind:8s} {64 * scale:4d} {shape:>10s} " + " ".join(f"{v:6.1f}" for v in med.values()) + f"  {counts}")
# Control: can the search find a latent when one certainly exists? The target is itself a decoded latent.
x, boxes = toy_vae.images("text", args.images, seed=7)
z0 = vae.encode(x)
hidden = z0 + float(z0.std()) * torch.randn(z0.shape, generator=torch.Generator().manual_seed(0))
target = vae.decode(hidden)
found = vae.decode(optimize_latent(vae.decode, target, z0, boxes, steps=args.steps))
before = [psnr(a, b, box) for a, b, box in zip(target, vae.decode(z0), boxes)]
after = [psnr(a, b, box) for a, b, box in zip(target, found, boxes)]
rows += [{"kind": "reachable target", "side": 64, "image": i, "crop_db": b, "best_latent_crop_db": a}
         for i, (b, a) in enumerate(zip(before, after))]
table["control: reachable target, 64"] = {"crop_db": st.median(before), "best_latent_crop_db": st.median(after)}
print(f"control, target is a decoded latent: crop {st.median(before):.1f} dB before the search, "
      f"{st.median(after):.1f} dB after (worst {min(after):.1f})")
path = labkit.write_run(LAB, "ceiling", rows, {
    "question": "Where does round-trip error concentrate, and does another latent recover the crop?",
    "workload": {"configuration": "toy autoencoder, synthetic images", "need_db": args.need_db},
    "aggregated_metrics": table,
    "known_limitations": ["toy autoencoder trained with MSE only", "synthetic content",
                          "a local latent search gives a lower bound on the best reachable PSNR"]})
print(f"wrote {len(rows)} rows to {path}")
