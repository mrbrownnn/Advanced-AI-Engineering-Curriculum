"""Lab A experiment 1: break one field of the pixel contract at a time.

24 synthetic uploads, two toy encoders. For every fault: the shift of the channel statistics,
delta_max, rho, and the cosine to the correct embedding (pooled, and the mean over patches).

    python experiments/run_faults.py
"""
import dataclasses
import pathlib
import sys

import numpy as np
import torch

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from geometry_ops import apply_policy  # noqa: E402
from pixels import allowed_range, channel_stats, load_rgb, normalize, preprocess, tensor_diff  # noqa: E402
from scenes import upload_set  # noqa: E402
from tiny_vit import CONFIGS, cosine, load  # noqa: E402

STATS_ALARM = 0.05      # declared before the run: a monitor would flag a mean or std that moves this much


def tensor(u, cfg, mean=None, std=None, background=(255, 255, 255)):
    rgb = apply_policy(load_rgb(u, background), cfg.policy, cfg.size)
    return normalize(rgb, mean or cfg.mean, std or cfg.std)


def again(x, cfg):
    return ((x.transpose(1, 2, 0) - np.float32(cfg.mean)) / np.float32(cfg.std)).transpose(2, 0, 1)


def raw(x, cfg):
    m, s = np.float32(cfg.mean)[:, None, None], np.float32(cfg.std)[:, None, None]
    return ((x * s + m) * 255 - m) / s


def swapped(u, cfg):
    return normalize(apply_policy(load_rgb(u), cfg.policy, cfg.size)[..., ::-1], cfg.mean, cfg.std)


OTHER = {"toy-clip": CONFIGS["toy-siglip"], "toy-siglip": CONFIGS["toy-clip"]}
FAULTS = {
    "normalized twice": lambda u, c: again(preprocess(u, c), c),
    "no /255": lambda u, c: raw(preprocess(u, c), c),
    "other encoder's constants": lambda u, c: tensor(u, c, OTHER[c.name].mean, OTHER[c.name].std),
    "BGR": swapped,
    "EXIF ignored": lambda u, c: preprocess(dataclasses.replace(u, orientation=1), c),
    "tRNS ignored": lambda u, c: preprocess(dataclasses.replace(u, trns=None), c),
    "alpha over black": lambda u, c: tensor(u, c, background=(0, 0, 0)),
    "torch resize": lambda u, c: preprocess(u, c, backend="torch"),
}

uploads = upload_set(seed=0, per_kind=4)
rows = []
for name, cfg in CONFIGS.items():
    model, (lo, hi) = load(name), allowed_range(cfg.mean, cfg.std)
    gold = [preprocess(u, cfg) for u in uploads]
    ref = model(torch.from_numpy(np.stack(gold)))
    for fault, make in FAULTS.items():
        cand = [np.ascontiguousarray(make(u, cfg), np.float32) for u in uploads]
        out = model(torch.from_numpy(np.stack(cand)))
        pooled, patch = cosine(out["pooled"], ref["pooled"]), cosine(out["patches"], ref["patches"]).mean(1)
        for i, u in enumerate(uploads):
            (m0, s0), (m1, s1) = channel_stats(gold[i]), channel_stats(cand[i])
            delta, rho = tensor_diff(cand[i], gold[i])
            rows.append({"encoder": name, "fault": fault, "image": u.name, "kind": u.kind, "delta_max": delta, "rho": rho,
                         "stats_shift": float(max(abs(m1 - m0).max(), abs(s1 - s0).max())),
                         "out_of_range": bool((cand[i].min((1, 2)) < lo - 1e-4).any() or (cand[i].max((1, 2)) > hi + 1e-4).any()),
                         "pooled_cos": float(pooled[i]), "patch_cos": float(patch[i])})

summary = {}
print(f"{'encoder':11s}{'fault':27s}{'kind':11s}{'stats shift':>18s}{'delta_max':>10s}{'rho':>6s}{'pooled cos':>16s}{'patch':>7s}  flags")
for name in CONFIGS:
    for fault in FAULTS:
        for kind in dict.fromkeys(u.kind for u in uploads):
            c = [r for r in rows if (r["encoder"], r["fault"], r["kind"]) == (name, fault, kind)]
            if not any(r["rho"] for r in c):
                continue            # this fault does nothing to this kind of file
            s, p = [r["stats_shift"] for r in c], [r["pooled_cos"] for r in c]
            agg = {"stats_shift_min": min(s), "stats_shift_max": max(s), "delta_max": max(r["delta_max"] for r in c),
                   "rho": float(np.mean([r["rho"] for r in c])), "pooled_cos_min": min(p), "pooled_cos_max": max(p),
                   "patch_cos": float(np.mean([r["patch_cos"] for r in c])),
                   "stats_alarm": sum(x > STATS_ALARM for x in s), "range_alarm": sum(r["out_of_range"] for r in c), "n": len(c)}
            summary[f"{name} / {fault} / {kind}"] = agg
            print(f"{name:11s}{fault:27s}{kind:11s}{min(s):9.3f}-{max(s):8.3f}{agg['delta_max']:10.3f}{agg['rho']:6.2f}"
                  f"{min(p):8.3f}-{max(p):7.3f}{agg['patch_cos']:7.3f}  stats {agg['stats_alarm']}/{len(c)} range {agg['range_alarm']}/{len(c)}")
print("fault and kind pairs that are not listed: the tensors are identical")
print("wrote", labkit.write_run(LAB, "faults", rows, {
    "question": "Which pixel faults move channel statistics, and which move the embedding?",
    "workload": {"configuration": "24 synthetic uploads (6 kinds), 2 toy encoders, 8 faults", "stats_alarm": STATS_ALARM},
    "aggregated_metrics": summary,
    "known_limitations": ["toy encoders trained on drawn shapes", "4 images per kind", "no real file decoding"]}))
