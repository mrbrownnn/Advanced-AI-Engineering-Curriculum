"""Lab B experiment 1: break one field of the embedding contract at a time.

    python experiments/run_contract.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from bugged_search import ShardedIndex, recall_at_k  # noqa: E402
from retrieval import cosine_report, paired_ranks, summarize, threshold_quality  # noqa: E402
from toy_clip import MEAN, STD, half, load, preprocess, unit  # noqa: E402
from toy_world import retrieval_set  # noqa: E402

N = 1000
raw, captions, _ = retrieval_set(N, seed=200)
WRAPS = ("{}", "a photo of {}", "a picture of {}", "a drawing of {}", "itap of {}", "art of {}", "a bad photo of {}")
eye = np.eye(N, dtype=bool)
rows, table = [], {}


def chw(x):
    return np.asarray(x, np.float32).transpose(0, 3, 1, 2)


small = half(raw)
cols = (np.arange(24) * 32 / 24).astype(int)
VIEWS = {"right transform": preprocess(raw),
         "crop 4 px off centre": chw((small[:, :, 8:32] - MEAN) / STD),
         "squash instead of crop": chw((small[:, :, cols] - MEAN) / STD),
         "no mean/std": chw(small[:, :, 4:28])}


def show(name, images, texts):
    """images and texts are used as given: normalization is part of the contract."""
    s = images @ texts.T
    out = {}
    for direction, ranks in (("i2t", paired_ranks(s)), ("t2i", paired_ranks(s.T))):
        out[direction] = r = summarize(ranks)
        rows.append({"condition": name, "direction": direction, **r})
    table[name] = out
    print(f"{name:40s}" + "".join(f"  {d} R@1/5/10 {r['R@1']:.3f} {r['R@5']:.3f} {r['R@10']:.3f} med {r['median_rank']:3d}"
                                  for d, r in out.items()))
    return s


models = {c: load(c) for c in "ab"}
img = {(c, v): models[c].image(x) for c in "ab" for v, x in VIEWS.items()}
txt = {(c, w): models[c].text([w.format(t) for t in captions]) for c in "ab" for w in WRAPS}
print(f"{N} pairs; a random ranking gives R@1/5/10 = {1 / N} {5 / N} {10 / N}")
for c in "ab":
    other = "b" if c == "a" else "a"
    u, t = img[c, "right transform"], txt[c, "{}"]
    base = show(f"{c}: contract kept", unit(u), unit(t))
    for w in WRAPS[1:]:
        show(f"{c}: caption as '{w}'", unit(u), unit(txt[c, w]))
    for v in list(VIEWS)[1:]:
        show(f"{c}: {v}", unit(img[c, v]), unit(t))
    show(f"{c}: image vectors not normalized", u, unit(t))
    show(f"{c}: text vectors not normalized", unit(u), t)
    show(f"{c}: images from {c}, texts from {other}", unit(u), unit(txt[other, "{}"]))
    table[f"{c}: cosines"] = rep = cosine_report(u, t)
    cut = rep["matched"][0]                                # keeps 95% of the matched pairs of this checkpoint
    cross = unit(img[other, "right transform"]) @ unit(txt[other, "{}"]).T
    table[f"{c}: cut-off"] = {"value": cut, "own": threshold_quality(base, eye, cut),
                              "on_other_checkpoint": threshold_quality(cross, eye, cut)}
    norms = np.linalg.norm(u, axis=1)
    print(f"{c}: cosines 5/50/95%: matched {np.round(rep['matched'], 3)}, random {np.round(rep['random'], 3)}; "
          f"centre distance {rep['centre_distance']:.3f}; image norms {norms.min():.1f} to {norms.max():.1f}")
    print(f"{c}: cut-off {cut:.3f}:", table[f"{c}: cut-off"], "\n")

# The production search path on the same embeddings, text -> image.
u, t = unit(img["a", "right transform"]), unit(txt["a", "{}"])
_, ids = ShardedIndex(u, shard_size=300).search(t, 10)
found = (ids == np.arange(N)[:, None]).any(axis=1)
table["sharded search"] = {"R@10": recall_at_k(ids, np.arange(N)), "R@10 from ranks": table["a: contract kept"]["t2i"]["R@10"]}
print("sharded search, a, t2i:", table["sharded search"])
rows += [{"condition": "sharded search", "query": int(q), "found_in_top_10": bool(f)} for q, f in enumerate(found)]
print("wrote", labkit.write_run(LAB, "contract", rows, {
    "question": "Which contract break costs more recall than the choice of caption wording?",
    "workload": {"configuration": f"{N} drawn two-shape images with one caption each, toy checkpoints a and b"},
    "aggregated_metrics": table,
    "known_limitations": ["toy encoder on drawn shapes", "one image sample, no intervals", "both checkpoints share a recipe"]}))
