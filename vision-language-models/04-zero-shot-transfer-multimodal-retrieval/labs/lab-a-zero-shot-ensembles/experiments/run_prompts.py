"""Lab A experiment 1: prompt sources and ensemble rules on ten drawn classes, two toy checkpoints.

    python experiments/run_prompts.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from classifier import (class_vectors, descriptor_scores, paired_interval, probability_ensemble,  # noqa: E402
                        topk_hits)
from toy_clip import load, preprocess, unit  # noqa: E402
from toy_world import (DEFAULT_TEMPLATE, DESCRIPTORS, SHAPES, SIMPLE_TEMPLATES, SYNONYMS, VOCAB,  # noqa: E402
                       hard_singles)

RANDOM_DRAWS = 10
raw, labels, _ = hard_singles(200, seed=100)
x = preprocess(raw)
words = [w for w in VOCAB[2:] if w not in SHAPES + SYNONYMS and w.rstrip("es") not in SHAPES]
rows, table, diffs = [], {}, {}

for ck in ("a", "b"):
    model = load(ck)
    u = unit(model.image(x))

    def embed(prompts):
        """prompts[c][m] -> (C, M, D) raw text features."""
        return model.text([p for row in prompts for p in row]).reshape(len(prompts), -1, 48)

    simple = embed([[t.format(s) for t in SIMPLE_TEMPLATES] for s in SHAPES])
    scores = {
        "bare label": u @ class_vectors(embed([[s] for s in SHAPES])).T,
        "one template": u @ class_vectors(embed([[DEFAULT_TEMPLATE.format(s)] for s in SHAPES])).T,
        "7 templates, embedding space": u @ class_vectors(simple).T,
        "7 templates, no re-normalization": u @ class_vectors(simple, renormalize=False).T,
        "7 templates, probability space": probability_ensemble(u, simple, model.scale),
        "descriptors, hand-written": descriptor_scores(u, embed([[f"a {s} {d}" for d in DESCRIPTORS[s]] for s in SHAPES])),
    }
    rng = np.random.default_rng(0)
    for i in range(RANDOM_DRAWS):                          # three random descriptors, the same for every class
        d = ["which is " + " ".join(rng.choice(words, 2)) for _ in range(3)]
        scores[f"random descriptors {i}"] = descriptor_scores(u, embed([[f"a {s} {e}" for e in d] for s in SHAPES]))
    for m, t in enumerate(SIMPLE_TEMPLATES):
        scores[f"single: {t}"] = u @ class_vectors(simple[:, m:m + 1]).T

    top1 = {k: topk_hits(s, labels, 1) for k, s in scores.items()}
    for k, s in scores.items():
        table[f"{ck} / {k}"] = {"top1": float(top1[k].mean()), "top5": float(topk_hits(s, labels, 5).mean())}
        rows.append({"checkpoint": ck, "classifier": k, "hits": "".join(map(str, top1[k]))})
        print(f"{ck} {k:36s} top-1 {top1[k].mean():.3f}  top-5 {table[f'{ck} / {k}']['top5']:.3f}")
    r = [f"random descriptors {i}" for i in range(RANDOM_DRAWS)]
    pairs = [("7 templates, embedding space", "one template"), ("one template", "bare label"),
             ("7 templates, no re-normalization", "7 templates, embedding space"),
             ("7 templates, probability space", "7 templates, embedding space"),
             ("descriptors, hand-written", "one template")]
    print(f"\n{ck}: paired differences in top-1, 95% bootstrap over images")
    for p, q in pairs + [("descriptors, hand-written", k) for k in r]:
        diffs[f"{ck} / {p} - {q}"] = d = paired_interval(top1[p], top1[q])
        print(f"  {p} - {q}: {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]")
    norms = np.linalg.norm(class_vectors(simple, renormalize=False), axis=1)
    table[f"{ck} / class-vector norms"] = dict(zip(SHAPES, norms.round(4).tolist()))
    print(f"{ck}: length of the mean over 7 templates {norms.min():.3f} to {norms.max():.3f}\n")

print("wrote", labkit.write_run(LAB, "prompts", rows, {
    "question": "Do templates, ensembles and descriptors beat simpler prompts on the same images?",
    "workload": {"configuration": "2000 drawn images, 10 classes, 2 toy checkpoints, 10 random descriptor draws"},
    "aggregated_metrics": {"accuracy": table, "paired_differences": {k: list(v) for k, v in diffs.items()}},
    "confidence": {"method": "paired bootstrap over images", "confidence_level": 0.95, "intervals": "paired_differences"},
    "known_limitations": ["toy encoder on drawn shapes", "descriptors written by hand, not by a language model",
                          "every template word occurred in training", "intervals do not cover training seeds"]}))
