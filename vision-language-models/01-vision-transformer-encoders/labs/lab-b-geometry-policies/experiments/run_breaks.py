"""Lab B experiment 2: is the kept box exact, and what do wrong fill, no filter and a 1 px shift do?

    python experiments/run_breaks.py
"""
import pathlib
import sys

import numpy as np
import torch

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB.parent / "_shared"), str(LAB / "fixtures")]
import labkit  # noqa: E402

labkit.use_impl(LAB)
from geometry import alias_period, kept_box, scales, to_encoder  # noqa: E402
from geometry_ops import apply_policy  # noqa: E402
from resample import resize  # noqa: E402
from scenes import draw, random_scene  # noqa: E402
from text_probe import line, load_probe, stamp  # noqa: E402
from tiny_vit import cosine, load  # noqa: E402

rows, out = [], {}
print("1. The crop box. Rows above r are painted white. Where does the edge land, and when does the crop notice it?")
for h, w, size in ((2340, 1080, 336), (1711, 803, 336), (1000, 333, 224), (640, 427, 56)):
    top, bottom, _, _ = kept_box(h, w, "crop")

    def crop(r):
        img = np.zeros((h, 8, 3), np.uint8)
        img[:r] = 255
        canvas = np.repeat(img, -(-w // 8), 1)[:, :w]
        return apply_policy(canvas, "crop", size)[:, size // 2, 0].astype(float)
    errs = [crop(int(r)).sum() / 255 - to_encoder(int(r), 0, h, w, size, "crop")[0]
            for r in np.linspace(top + .2 * (bottom - top), bottom - .2 * (bottom - top), 7)]
    first = next(r for r in range(max(int(top) - 40, 1), int(top) + 41) if crop(r).any())
    rec = {"part": "box", "h": h, "w": w, "size": size, "predicted_top": top, "first_row_with_influence": first,
           "edge_error_px": [float(e) for e in errs]}
    rows.append(rec)
    out[f"box {h}x{w} to {size}"] = {"max_edge_error_px": float(np.abs(errs).max()), "predicted_top": top, "first_influence": first}
    print(f"   {h}x{w} -> {size}: edge error {min(errs):+.2f} to {max(errs):+.2f} encoder px; box starts at row {top:.1f}, "
          f"row {first - 1} already leaks in ({(top - first + 1) * scales(h, w, size, 'crop')[0]:.1f} encoder px above it)")

print("2. Stripes at 6x downsampling, no filter against antialiased")
for period in (2.5, 5, 6.5, 7, 24):
    x = np.arange(2016) + .5
    img = np.repeat(np.repeat(np.round(127 + 100 * np.cos(2 * np.pi * x / period)).astype(np.uint8)[None, :, None], 48, 0), 3, 2)
    c = {b: float(resize(img, 8, 336, b)[4, 8:-8, 0].std()) for b in ("noaa", "torch", "pil8")}
    rows.append({"part": "stripes", "period": period, **c})
    out[f"stripes {period} px"] = {"alias_period_px": alias_period(period, 6), "contrast": c}
    print(f"   period {period:4} px: predicted alias period {alias_period(period, 6):6.1f} px; contrast (std, levels) "
          + "  ".join(f"{b} {v:.1f}" for b, v in c.items()))

print("3. Text on a tall screenshot at 6.96x, and backend differences")
probe, hits = load_probe(), {b: [[], []] for b in ("pil8", "torch", "noaa")}
diffs = {"torch": [], "noaa": []}
for i in range(24):
    rng = np.random.default_rng([3, i])
    base = np.full((2340, 1080, 3), rng.uniform(170, 250, 3).round(), np.uint8)
    glyph = (20, 28, 40)[i % 3]
    ink, colour, at = line(rng, glyph, 40)[:, :860], rng.uniform(0, 80, 3), int(rng.integers(100, 2200))
    for kind, text in enumerate((True, False)):
        img = stamp(base, ink, at, 100, colour, text)
        got = {b: apply_policy(img, "pad", 336, b) for b in hits}
        for b, g in got.items():
            hits[b][kind].append(bool(probe(g[None])[0] > 0))
        if text:
            for b in diffs:
                d = np.abs(got[b].astype(int) - got["pil8"])
                diffs[b].append((float(d.mean()), int(d.max()), float((d > 0).mean())))
for b, (yes, no) in hits.items():
    out[f"text {b}"] = {"found": float(np.mean(yes)), "false_alarm": float(np.mean(no))}
    extra = ""
    if b in diffs:
        m = np.array(diffs[b])
        out[f"text {b}"].update(mean_levels=float(m[:, 0].mean()), max_levels=int(m[:, 1].max()), rho=float(m[:, 2].mean()))
        extra = f"; against pil8 mean {m[:, 0].mean():.3f}, max {m[:, 1].max():.0f} levels, rho {m[:, 2].mean():.3f}"
    rows.append({"part": "text", "backend": b, **out[f"text {b}"]})
    print(f"   {b:5s} found {np.mean(yes):.2f}, bars called text {np.mean(no):.2f}{extra}")

print("4. toy-clip on 48 wide drawn photos: cosine to the unbroken policy (pooled, mean patch)")
model = load("toy-clip")
rng = np.random.default_rng(4)
scenes = [random_scene(rng) for _ in range(48)]
images = [draw(s, 150, 240, 4.0, i)[0] for i, s in enumerate(scenes)]
mean, std = torch.tensor(model.cfg.mean), torch.tensor(model.cfg.std)


def embed(**kw):
    x = np.stack([apply_policy(im, size=56, **kw) for im in images])
    return x, model(((torch.from_numpy(x).float() / 255 - mean) / std).permute(0, 3, 1, 2))


for name, good, bad in (("pad with 0", {"policy": "pad"}, {"policy": "pad", "fill": (0, 0, 0)}),
                        ("crop shifted 1 px", {"policy": "crop"}, {"policy": "crop", "crop_shift": 1}),
                        ("no antialias", {"policy": "crop"}, {"policy": "crop", "backend": "noaa"}),
                        ("squash for crop", {"policy": "crop"}, {"policy": "squash"})):
    (x0, e0), (x1, e1) = embed(**good), embed(**bad)
    d = np.abs(x1.astype(int) - x0)
    pooled, patch = cosine(e1["pooled"], e0["pooled"]), cosine(e1["patches"], e0["patches"])
    rec = {"rho": float((d > 0).mean()), "mean_levels": float(d.mean()), "max_levels": int(d.max()),
           "pooled_cos_mean": float(pooled.mean()), "pooled_cos_min": float(pooled.min()), "patch_cos_mean": float(patch.mean())}
    out[name] = rec
    rows.append({"part": "toy-clip", "break": name, **rec})
    print(f"   {name:18s} rho {rec['rho']:.2f}  mean {rec['mean_levels']:5.1f}  max {rec['max_levels']:3d} levels  pooled "
          f"{rec['pooled_cos_mean']:.3f} (min {rec['pooled_cos_min']:.3f})  patch {rec['patch_cos_mean']:.3f}")
print("wrote", labkit.write_run(LAB, "breaks", rows, {
    "question": "How exact is the kept-fraction formula, and what do three geometry breaks do?",
    "workload": {"configuration": "edge images, cosine stripes, 24 text pages, 48 drawn photos"},
    "aggregated_metrics": out,
    "known_limitations": ["toy encoder and toy probe", "one page size for the backend comparison"]}))
