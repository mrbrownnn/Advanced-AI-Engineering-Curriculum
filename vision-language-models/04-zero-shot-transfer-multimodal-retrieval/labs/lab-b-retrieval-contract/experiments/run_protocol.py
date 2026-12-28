"""Lab B experiment 2: duplicates, low precision, and five captions per image.

    python experiments/run_protocol.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from retrieval import multi_positive_ranks, paired_ranks, summarize, tied_queries  # noqa: E402
from toy_clip import load, preprocess, unit  # noqa: E402
from toy_world import retrieval_set  # noqa: E402

N, D = 1000, 50
raw, captions, five = retrieval_set(N, seed=200)
model = load("a")
u, t = unit(model.image(preprocess(raw))), unit(model.text(captions))
table, rows = {}, []


def show(name, scores, positive, ranks=None):
    ranks = multi_positive_ranks(scores, positive) if ranks is None else ranks
    table[name] = r = {**summarize(ranks), "tied_queries": tied_queries(scores, positive), "candidates": scores.shape[1]}
    rows.append({"condition": name, **r})
    print(f"{name:52s} R@1/5/10 {r['R@1']:.3f} {r['R@5']:.3f} {r['R@10']:.3f}  median {r['median_rank']:2d}  "
          f"tied queries {r['tied_queries']}")
    return ranks


eye = np.eye(N, dtype=bool)
s = np.round(u @ t.T, 9)                                    # equal texts must tie on every machine
print("one caption per image")
show("i2t, 1000 pairs", s, eye, paired_ranks(s))
show("t2i, 1000 pairs", s.T, eye, paired_ranks(s.T))

print("\nthe first 50 images (and their captions) are appended again: 1050 pairs")
both = np.r_[np.arange(N), np.arange(D)]
sd = s[np.ix_(both, both)]
eye2 = np.eye(N + D, dtype=bool)
same = both[:, None] == both[None]
for name, m in (("i2t", sd), ("t2i", sd.T)):
    r = show(f"{name}, one positive", m, eye2, paired_ranks(m))
    table[f"{name}, one positive"]["R@1_by_group"] = g = {
        "originals of the 50": float((r[:D] < 1).mean()), "appended copies": float((r[N:] < 1).mean()),
        "never duplicated": float((r[D:N] < 1).mean())}
    print("     R@1 by group", {k: round(v, 3) for k, v in g.items()})
    show(f"{name}, every copy is a positive", m, same)

print("\nstored scores in low precision, t2i")
for step in (1 / 1000, 1 / 100, 1 / 20):
    m = np.round(s.T / step) * step
    show(f"scores rounded to {step:g}", m, eye, paired_ranks(m))

print("\nfive captions per image")
flat = [c for row in five for c in row]
t5 = unit(model.text(flat))
owner = np.repeat(np.arange(N), 5)
s5 = np.round(u @ t5.T, 9)
show("i2t, 5 positives among 5000 captions", s5, np.arange(N)[:, None] == owner[None])
show("t2i, 5000 caption queries, 1000 images", s5.T, owner[:, None] == np.arange(N)[None])
first = s5[:, ::5]
show("i2t, first caption only, 1000 captions", first, eye, paired_ranks(first))
show("t2i, first caption only", first.T, eye, paired_ranks(first.T))
print(f"{len(flat)} captions, {len(set(flat))} distinct")
table["distinct_captions"] = len(set(flat))
print("wrote", labkit.write_run(LAB, "protocol", rows, {
    "question": "How far do duplicates, precision and the positives protocol move Recall@K of one fixed model?",
    "workload": {"configuration": f"{N} drawn two-shape images, 1 or 5 captions each, toy checkpoint a"},
    "aggregated_metrics": table,
    "known_limitations": ["toy encoder on drawn shapes", "generated captions repeat more often than human ones"]}))
