"""Lab A experiment 2: what the softmax means, and four ways to break the classifier.

    python experiments/run_breaks.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from classifier import class_vectors, fit_thresholds, paired_interval, probabilities, topk_hits  # noqa: E402
from toy_clip import MEAN, STD, half, load, preprocess, unit  # noqa: E402
from toy_world import DEFAULT_TEMPLATE, SHAPES, SYNONYMS, hard_singles, pair, render  # noqa: E402

model = load("a")
raw, labels, _ = hard_singles(200, seed=100)
u = unit(model.image(preprocess(raw)))


def weights(names):
    return class_vectors(model.text([DEFAULT_TEMPLATE.format(s) for s in names])[:, None])


W, out, rows = weights(SHAPES), {}, []
base = topk_hits(u @ W.T, labels)


def show(name, hits, probs=None):
    d = paired_interval(hits, base)
    out[name] = {"top1": float(hits.mean()), "minus_baseline": list(d)}
    text = f"{name:44s} top-1 {hits.mean():.3f}  diff {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]"
    if probs is not None:
        out[name]["mean_max_probability"] = float(probs.max(1).mean())
        text += f"  mean max-p {probs.max(1).mean():.3f}"
    rows.append({"condition": name, **out[name]})
    print(text)


print(f"trained scale {model.scale:.1f}")
for scale in (10, model.scale, 100):
    show(f"scale {scale:.0f}", topk_hits(u @ W.T, labels), probabilities(u @ W.T, scale))

names = SHAPES + SYNONYMS
s20 = u @ weights(names).T
show("20 candidates: 10 classes + 10 synonyms", topk_hits(s20, labels), probabilities(s20, model.scale))
show("  same, a synonym counts as correct", (s20.argmax(1) % 10 == labels).astype(int))

# The transform. "Hand-written" = squash the whole image to 24 x 24 with nearest pixels, no mean and std.
cols = (np.arange(24) * 64 / 24 + 1).astype(int)
squash = raw[:, 1::2][:, :, cols].astype(np.float32) / 255
transforms = {
    "own transform: squash, no mean/std": squash,
    "own transform: squash, with mean/std": (squash - MEAN) / STD,
    "own transform: right crop, no mean/std": half(raw)[:, :, 4:28],
}
for name, x in transforms.items():
    s = unit(model.image(x.transpose(0, 3, 1, 2))) @ W.T
    show(name, topk_hits(s, labels), probabilities(s, model.scale))

# Tags that do not exclude each other: every image holds two different shapes.
rng = np.random.default_rng(5)
scenes = [pair(rng)[0] for _ in range(1200)]
present = np.array([[s in {o.shape for o in objs} for s in SHAPES] for objs in scenes])
sc = unit(model.image(preprocess(np.stack([render(o, rng, 25) for o in scenes])))) @ W.T
fit, test = slice(0, 600), slice(600, 1200)
cut = fit_thresholds(sc[fit], present[fit])
tags = {"softmax > 0.5": probabilities(sc[test], model.scale) > 0.5, "per-class cosine threshold": sc[test] >= cut}
print("\ntwo-shape images, 600 test images")
for name, said in tags.items():
    hit = (said & present[test]).sum()
    r = {"precision": float(hit / said.sum()), "recall": float(hit / present[test].sum()),
         "images_with_both_tags": float(((said & present[test]).sum(1) == 2).mean()),
         "max_tags_per_image": int(said.sum(1).max())}
    out[f"tags / {name}"] = r
    rows.append({"condition": f"tags / {name}", **r})
    print(f"  {name:28s}", {k: round(v, 3) for k, v in r.items()})
print("  thresholds", dict(zip(SHAPES, cut.round(3).tolist())))

print("wrote", labkit.write_run(LAB, "breaks", rows, {
    "question": "What do scale, candidate set, transform and a 0.5 cut-off do to one fixed encoder?",
    "workload": {"configuration": "2000 single-shape and 1200 two-shape drawn images, toy checkpoint a, one template"},
    "aggregated_metrics": {**out, "thresholds": cut.tolist()},
    "confidence": {"method": "paired bootstrap over images", "confidence_level": 0.95, "intervals": "minus_baseline"},
    "known_limitations": ["toy encoder on drawn shapes", "one checkpoint", "tag images are easier (less noise)"]}))
