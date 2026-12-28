"""Lab D experiment 2: VCD on captions. Per-step gap between the branches, CHAIR with length, and cost.

Run it before and after you repair starter/bugged_vcd.py, and keep both results.

    python experiments/run_captions.py
"""
import pathlib
import sys
import time

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB, "lab-a-chair-say-less")
import toy_vlm as M  # noqa: E402
import toy_world as W  # noqa: E402
from bugged_vcd import vcd_generate  # noqa: E402
from chair import caption_mentions, chair, match_mentions, read_synonyms  # noqa: E402
from contrast import constrain, contrast, diffuse  # noqa: E402
from stats import bootstrap_images  # noqa: E402

N = 300
syn = read_synonyms("\n".join(", ".join((c, *W.SYNONYMS.get(c, ()))) for c in W.CATEGORIES))
scenes = W.make_scenes(N, seed=411)
images, truth = W.images(scenes), [set(s.objects) for s in scenes]
model, prompts = M.load("base"), [W.prompt_ids("detail")] * N
raw, table, ments, gaps = [], {}, {}, {}


def run(name, seed, distorted=None, combine=None):
    trace, start = [], time.perf_counter()
    if distorted is None:
        caps = M.generate(model, prompts, images, sample_seed=seed, process=combine)
    else:
        caps = vcd_generate(model, prompts, images, distorted, combine, sample_seed=seed, trace=trace)
    ms = 1000 * (time.perf_counter() - start) / N
    ments[name] = [caption_mentions(c, syn) for c in caps]
    r = table[name] = {**chair(ments[name], truth), "words": float(np.mean([len(c.split()) for c in caps])),
                       "ms_per_caption": ms, "prefills": 1 if distorted is None else 2,
                       "object_recall": sum(len({c for c, _ in m} & t) for m, t in zip(ments[name], truth)) / sum(map(len, truth))}
    gaps[name] = [float((a - b).abs().amax(-1)[live].mean()) for a, b, live in trace if live.any()]
    raw.extend({"setting": name, "image": i, "caption": c} for i, c in enumerate(caps))
    print(f"{name:26s} CHAIR_i {r['chair_i']:.3f} CHAIR_s {r['chair_s']:.3f} mentions {r['mentions']:.2f} recall {r['object_recall']:.3f} "
          f"words {r['words']:.1f} | prefills {r['prefills']} {ms:.2f} ms")


for mode, seed in (("greedy", None), ("sample", 1)):
    run(mode, seed)
    run(f"{mode}, constraint only", seed, combine=lambda x: constrain(x, .1))
    for step in (500, 999):
        run(f"{mode}, VCD step={step}", seed, diffuse(images, step, seed=412), lambda c, n: contrast(c, n, 1.0, .1))

print("\nmean over captions of the largest logit difference between the branches, by step")
for name, g in gaps.items():
    if g:
        print(f"  {name:26s} " + " ".join(f"{x:.1f}" for x in g[:30]))
print("\nchange of CHAIR_s against the same decoding mode, raw and at matched mentions")
matched = {}
for mode in ("greedy", "sample"):
    for other in (f"{mode}, constraint only", f"{mode}, VCD step=500", f"{mode}, VCD step=999"):
        res = []
        for a, b in ((ments[mode], ments[other]), match_mentions(ments[mode], ments[other])):
            d = np.array([float(any(c not in t for c, _ in y)) - float(any(c not in t for c, _ in x)) for x, y, t in zip(a, b, truth)])
            res.append((float(d.mean()), bootstrap_images(N, lambda ix: d[ix].mean())))
        matched[other] = res
        print(f"  {other:26s} raw {res[0][0]:+.3f} {res[0][1]}   matched {res[1][0]:+.3f} {res[1][1]}")
print("wrote", labkit.write_run(LAB, "captions", raw, {
    "question": "Do the two branches stay apart, and does VCD lower CHAIR at the same length?",
    "workload": {"configuration": f"toy model `base`, {N} synthetic scenes, detailed captions, alpha 1, beta 0.1; true scenes as ground truth"},
    "aggregated_metrics": {"table": table, "gap_by_step": gaps, "chair_s_change": matched},
    "confidence": {"method": "bootstrap over images, paired; one sampling seed", "confidence_level": 0.95, "intervals": "chair_s_change"},
    "known_limitations": ["toy model", "wall time of a small CPU model"]}))
