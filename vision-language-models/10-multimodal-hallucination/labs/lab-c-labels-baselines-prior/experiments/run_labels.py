"""Lab C experiment 1: one set of predictions, three label files.

The "original" file is made from annotations with errors; the corrected file uses the true scenes. The error
rates are inputs, set near the rates that Lesson 10.4 quotes. The toy cannot confirm them.

    python experiments/run_labels.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB, "lab-b-one-output-many-numbers")
import toy_vlm as M  # noqa: E402
import toy_world as W  # noqa: E402
from priors import constant_baselines, fingerprint, ranks, recall_ceiling, relabel  # noqa: E402
from scoring import counts, lmms, metrics  # noqa: E402
from stats import bootstrap_images  # noqa: E402

N = 500
scenes = W.make_scenes(N, seed=302)
images = W.images(scenes)

present, corrected = W.faulty_labels(scenes, seed=301)


def push(bias):
    """Add bias to the logit of 'Yes': the same weights with another answer threshold."""
    def process(logits):
        logits = logits.clone()
        logits[:, W.ID["Yes"]] += bias
        return logits
    return process


MODELS = {"base": ("base", None), "early": ("early", None), "base, Yes +1": ("base", push(1.0)), "base, Yes -1": ("base", push(-1.0))}
nets = {n: M.load(n) for n in ("base", "early")}
raw, out = [], {}
for split in ("random", "popular", "adversarial"):
    rows = W.pope_file(present, split, seed=303)
    new = relabel(rows, corrected)
    old_copy = [r for i, r in enumerate(rows) if not (r["label"] == "no" and i % 6 == 5 and r["image_id"] % 5 == 0)]
    files = {"original": rows, "corrected": new, "short copy": old_copy}
    rec = out[split] = {"recall_ceiling": recall_ceiling(rows, corrected), "files": {}, "scores": {}}
    print(f"\n{split}: recall ceiling of a perfect perceiver on the original labels {rec['recall_ceiling']:.3f}")
    for name, f in files.items():
        fp, base = fingerprint(f), constant_baselines(r["label"] for r in f)
        rec["files"][name] = {**fp, **base}
        print(f"  {name:10s} rows {fp['rows']} yes {fp['yes']} no {fp['no']} sha {fp['sha256'][:10]}  best constant {base['best']:.3f}")
    preds = {}
    for m, (net, process) in MODELS.items():
        texts = M.generate(nets[net], [W.prompt_ids("word", r["object"]) for r in rows],
                           images[sorted({r["image_id"] for r in rows})], per_image=6, max_new=3, process=process)
        preds[m] = {r["question_id"]: lmms(t) for r, t in zip(rows, texts)}
    raw += [{"split": split, "q": r["question_id"], "label": r["label"], "corrected": corrected[r["image_id"], r["object"]],
             **{m: p[r["question_id"]] for m, p in preds.items()}} for r in rows]
    for name, f in files.items():
        score = {m: metrics(counts([p[r["question_id"]] for r in f], [r["label"] for r in f])) for m, p in preds.items()}
        rk = {k: ranks({m: v[k] for m, v in score.items()}) for k in ("acc", "f1")}
        rec["scores"][name] = {"metrics": score, "ranks": rk}
        for m, v in score.items():
            print(f"  {name:10s} {m:13s} " + "  ".join(f"{k} {v[k]:.3f}" for k in ("acc", "p", "r", "f1", "yes"))
                  + f"   rank acc {rk['acc'][m]} f1 {rk['f1'][m]}")
    ids = sorted({r["image_id"] for r in rows})
    for name, f in (("original", rows), ("corrected", new)):
        d = {i: np.zeros(2) for i in ids}
        for r in f:
            q = r["question_id"]
            d[r["image_id"]] += (int(preds["base"][q] == r["label"]) - int(preds["base, Yes -1"][q] == r["label"]), 1)
        a = np.array([d[i] for i in ids])
        ci = bootstrap_images(len(a), lambda ix: a[ix, 0].sum() / a[ix, 1].sum())
        rec["scores"][name]["base_minus_no_leaning"] = [float(a[:, 0].sum() / a[:, 1].sum()), ci]
        print(f"  {name}: accuracy of base minus 'Yes -1' {a[:, 0].sum() / a[:, 1].sum():+.4f} {ci}")
print("wrote", labkit.write_run(LAB, "labels", raw, {
    "question": "What do label corrections and a different file do to scores, baselines and ranks?",
    "workload": {"configuration": f"{N} synthetic scenes; two toy checkpoints, one of them at three answer thresholds"},
    "aggregated_metrics": out,
    "confidence": {"method": "bootstrap over images, paired", "confidence_level": 0.95, "intervals": "base_minus_no_leaning"},
    "known_limitations": ["label error rates are inputs", "toy models"]}))
