"""Lab A experiment 2: break the autoencoder contract one part at a time.

    python experiments/run_contract_breaks.py

Decode times are real times of the toy decoder on your CPU. The fp16 part uses a decoder whose
inner gain is raised on purpose, because the toy decoder does not overflow by itself.
"""
import pathlib
import statistics as st
import sys
import time

import torch

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
import toy_vae  # noqa: E402
from latent import fit_scale_factor, to_decoder, to_denoiser  # noqa: E402
from measure import decode_tiled, overflow_layers, psnr  # noqa: E402

vae, other = toy_vae.load("family_a"), toy_vae.load("family_b")
rows = []


def score(name, x, y, **extra):
    img = toy_vae.to_image(y)
    row = {"case": name, "side": x.shape[-1], "median_db": st.median(psnr(a, b) for a, b in zip(x, img)),
           "mean_level": float(img.mean()), "contrast": float(img.std()), **extra}
    rows.append(row)
    print(f"{name:32s} {row['median_db']:5.1f} dB  mean {row['mean_level']:.2f}  contrast {row['contrast']:.2f}  {extra or ''}")


x = torch.cat([toy_vae.images(k, 6, seed=9)[0] for k in toy_vae.KINDS])
raw = vae.encode(x)
sf, sf_other = fit_scale_factor(raw), fit_scale_factor(other.encode(x))
z = to_denoiser(raw, sf)
print(f"scale factor: family_a {sf:.4f}, family_b {sf_other:.4f}; "
      f"original mean {float(x.mean()):.2f}, contrast {float(x.std()):.2f}")
for kind, part in zip(toy_vae.KINDS, raw.split(6)):
    each = [fit_scale_factor(p) for p in part]
    rows.append({"case": "scale factor by content", "kind": kind, "scale_factor": fit_scale_factor(part), "per_image": each})
    print(f"  fitted on {kind:8s} only: {rows[-1]['scale_factor']:.4f}; one image at a time: {min(each):.4f} to {max(each):.4f}")
score("contract respected", x, vae.decode(to_decoder(z, sf)))
score("decode without the scale factor", x, vae.decode(z))
score("scale factor applied twice", x, vae.decode(to_decoder(to_decoder(z, sf), sf)))
score("scale factor of family_b", x, vae.decode(to_decoder(z, sf_other)))
score("decoder of family_b", x, other.decode(to_decoder(z, sf_other)))

big = torch.cat([toy_vae.images(k, 2, seed=9, scale=2)[0] for k in toy_vae.KINDS])
zb = vae.encode(big)
full = vae.decode(zb)
print("\ntiled decoding at side 128 (latent 16x16)")
for tile, overlap in ((16, 0), (8, 0), (8, 2), (8, 4), (4, 0), (4, 2)):
    near = torch.zeros(128, dtype=torch.bool)
    for start in range(tile - overlap, 16, tile - overlap) if tile < 16 else ():
        near[max(0, 8 * start - 4):8 * start + 4] = True
    mask = near[:, None] | near[None, :]
    times, out = [], None
    for _ in range(4):              # the first run is a warm-up and is dropped
        begin = time.perf_counter()
        out = decode_tiled(vae.decode, zb, tile, overlap, toy_vae.F)
        times.append(time.perf_counter() - begin)
    gap = (toy_vae.to_image(out) - toy_vae.to_image(full)).square().mean((0, 1))
    score(f"tile {tile}, overlap {overlap}", big, out, decode_ms=round(1000 * st.median(times[1:]), 1),
          largest_activation_kib=toy_vae.WIDTH * (2 * tile) ** 2 * 4 / 1024,
          rms_near_tile_starts=round(float(gap[mask].mean().sqrt()), 4) if tile < 16 else 0.0,
          rms_elsewhere=round(float(gap[~mask].mean().sqrt()), 4))

print("\nfp16 decoding; gain k is undone by the next layer, so the fp32 output should not change")
for k in (1, 1000, 10000, 30000, 100000):
    hot = vae.with_gain(float(k))
    predicted = overflow_layers(hot.peaks(raw))
    half = vae.with_gain(float(k)).half().decode(raw.half())
    bad = (~torch.isfinite(half)).float().mean((1, 2, 3))
    score(f"gain {k}, fp32", x, hot.decode(raw), predicted_overflow=predicted)
    score(f"gain {k}, fp16", x, half, nonfinite=round(float(bad.mean()), 4), images_hit=int((bad > 0).sum()))
path = labkit.write_run(LAB, "contract-breaks", rows, {
    "question": "Which part of the autoencoder contract produces which visible defect?",
    "workload": {"configuration": "toy autoencoder, 24 images at side 64, 8 at side 128"},
    "aggregated_metrics": {r["case"]: r["median_db"] for r in rows if "median_db" in r},
    "known_limitations": ["fp16 overflow is provoked by a chosen gain; it does not show when a real decoder overflows",
                          "activation sizes are arithmetic, not measured memory"]})
print(f"wrote {len(rows)} rows to {path}")
