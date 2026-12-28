"""Lab B: generate raw outputs once, then score the same text with every parser and harness.

Outputs come from the toy model in _shared/. The parsers and count rules are the subject; the accuracy is not.

    python experiments/run_rescore.py
"""
import pathlib
import sys
from collections import Counter

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
import toy_vlm as M  # noqa: E402
import toy_world as W  # noqa: E402
from scoring import clustered_se, counts, design_se, lmms, metrics, official, repope, spread, vcd  # noqa: E402

N = 500
SCORERS = {"official POPE": (official, "b328f2b"), "VCD": (vcd, "b328f2b"), "RePOPE": (repope, "drop"),
           "lmms-eval pre-#1592": (lmms, "pre-1592"), "lmms-eval f95f681": (lmms, "f95f681"),
           "lmms-eval b328f2b": (lmms, "b328f2b")}
scenes = W.make_scenes(N, seed=201)
images, model = W.images(scenes), M.load("base")
raw, table, cells = [], {}, {}
for split in ("random", "popular", "adversarial"):
    rows = W.pope_file([s.objects for s in scenes], split, seed=202)
    labels, ids = [r["label"] for r in rows], [r["image_id"] for r in rows]
    for kind, suffix in (("word", "one-word suffix"), ("free", "no suffix")):
        name = f"{split}, {suffix}"
        outs = M.generate(model, [W.prompt_ids(kind, r["object"]) for r in rows], images, per_image=6, max_new=16)
        raw += [{"cell": f"{split}/{kind}", "q": r["question_id"], "object": r["object"], "label": r["label"], "output": o}
                for r, o in zip(rows, outs)]
        print(f"\n{name}: {len(rows)} questions, outputs start with {Counter(o.split()[0] for o in outs).most_common(5)}")
        for scorer, (parser, harness) in SCORERS.items():
            preds = [parser(o, y) for o, y in zip(outs, labels)]
            c = counts(preds, labels)
            m = table.setdefault(name, {})[scorer] = {**metrics(c, harness), "unread": c["unread_pos"] + c["unread_neg"]}
            print(f"  {scorer:21s} " + "  ".join(f"{k} {m[k]:.3f}" for k in ("acc", "p", "r", "f1", "yes")) + f"  unread {m['unread']}")
        correct = [p == y for p, y in zip([official(o) for o in outs], labels)]
        acc = sum(correct) / len(correct)
        t = table[name].values()
        cells[name] = {"parse_rate": 1 - table[name]["lmms-eval b328f2b"]["unread"] / len(rows),
                       "old_recall": table[name]["lmms-eval f95f681"]["r"],
                       "pre1592_yes": table[name]["lmms-eval pre-#1592"]["yes"],
                       "se_simple": design_se(acc, len(rows)), "se_clustered": clustered_se(correct, ids),
                       **{f"spread_{k}": spread(m[k] for m in t) for k in ("acc", "p", "r", "f1", "yes")}}
        s = cells[name]
        print(f"  spread: acc {s['spread_acc']:.3f}  r {s['spread_r']:.3f}  f1 {s['spread_f1']:.3f}  yes {s['spread_yes']:.3f}"
              f"   SE of accuracy: simple {s['se_simple']:.4f}, clustered {s['se_clustered']:.4f}")

print("\nparse rate against the old lmms-eval recall")
for name, s in sorted(cells.items(), key=lambda x: x[1]["parse_rate"]):
    print(f"  {name:30s} parse rate {s['parse_rate']:.3f}  recall f95f681 {s['old_recall']:.3f}  "
          f"recall b328f2b {table[name]['lmms-eval b328f2b']['r']:.3f}  yes-ratio before #1592 {s['pre1592_yes']:.3f}")
print("wrote", labkit.write_run(LAB, "rescore", raw, {
    "question": "How far does the POPE number move when only the parser or the harness changes?",
    "workload": {"configuration": f"toy model `base`, {N} synthetic scenes, 6 questions per image, 3 splits, 2 prompts, greedy"},
    "aggregated_metrics": {"table": table, "cells": cells},
    "known_limitations": ["toy model", "the lmms-eval extractor is a simplified version written from the lesson text"]}))
