"""Lab B experiment 1: which text survives crop, pad and squash?

Drawn pages in four sizes. A line of glyph bitmaps, or a flat bar of the same ink, sits at the top, middle or
bottom. A small probe (P = 14, S = 336) says whether there is text. A line and its bar form a pair.

    python experiments/run_policies.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB.parent / "_shared"), str(LAB / "fixtures")]
import labkit  # noqa: E402

labkit.use_impl(LAB)
from geometry import distortion, glyph_in_patches, kept_box, kept_fraction  # noqa: E402
from geometry_ops import apply_policy  # noqa: E402
from text_probe import line, load_probe, stamp  # noqa: E402

SIZE, PATCH = 336, 14
PAGES = {"screenshot tall": (2340, 1080), "screenshot wide": (1080, 2340), "receipt": (2700, 800), "photo 4:3": (1512, 2016)}
GLYPHS, PLACES, SEEDS = (14, 20, 32, 56), {"top": .06, "middle": .5, "bottom": .94}, 2
probe = load_probe()
rows = []
for page, (h, w) in PAGES.items():
    for glyph in GLYPHS:
        for place, where in PLACES.items():
            for seed in range(SEEDS):
                rng = np.random.default_rng([h, w, glyph, seed])
                base = np.full((h, w, 3), rng.uniform(170, 250, 3).round(), np.uint8)
                ink = line(rng, glyph, 40)[:, : int(.8 * w)]
                top, left = int(where * h - glyph / 2), int((w - ink.shape[1]) / 2)
                pair = [stamp(base, ink, top, left, rng.uniform(0, 80, 3), text) for text in (True, False)]
                for policy in ("crop", "pad", "squash"):
                    logit = probe(np.stack([apply_policy(p, policy, SIZE) for p in pair])).numpy()
                    y0, y1, _, _ = kept_box(h, w, policy)
                    inside = y0 <= top and top + glyph <= y1
                    rows.append({"page": page, "glyph_px": glyph, "place": place, "seed": seed, "policy": policy,
                                 "glyph_patches": glyph_in_patches(glyph, h, w, SIZE, PATCH, policy), "kept": inside,
                                 "found": bool(logit[0] > 0), "false_alarm": bool(logit[1] > 0)})


def rate(c, key="found"):
    return float(np.mean([r[key] for r in c])) if c else float("nan")


summary = {}
print("page               policy  kept  distortion |  found by place (top / middle / bottom) |  found by glyph px " + str(GLYPHS))
for page, (h, w) in PAGES.items():
    for policy in ("crop", "pad", "squash"):
        c = [r for r in rows if (r["page"], r["policy"]) == (page, policy)]
        agg = {"kept_fraction": kept_fraction(h, w, policy), "distortion": distortion(h, w, policy), "found": rate(c),
               "false_alarm": rate(c, "false_alarm"),
               "by_place": {p: rate([r for r in c if r["place"] == p]) for p in PLACES},
               "by_glyph": {g: rate([r for r in c if r["glyph_px"] == g]) for g in GLYPHS}}
        summary[f"{page} / {policy}"] = agg
        print(f"{page:18s} {policy:7s}{agg['kept_fraction']:5.2f}{agg['distortion']:8.2f}     | "
              + "  ".join(f"{v:.2f}" for v in agg["by_place"].values()) + "  all " + f"{agg['found']:.2f} | "
              + "  ".join(f"{v:.2f}" for v in agg["by_glyph"].values()) + f" | false alarms {agg['false_alarm']:.2f}")
bins = {}
for policy in ("crop", "pad", "squash"):
    for lo, hi in ((0, .15), (.15, .25), (.25, .4), (.4, .7), (.7, 9)):
        c = [r for r in rows if r["policy"] == policy and r["kept"] and lo <= r["glyph_patches"] < hi]
        if c:
            bins[f"{policy} / {lo}-{hi} patches"] = {"found": rate(c), "n": len(c)}
print("text that was kept, by glyph height in patches:")
for k, v in bins.items():
    print(f"  {k:26s} found {v['found']:.2f}  (n {v['n']})")
cut = [r for r in rows if not r["kept"]]
print(f"text outside the kept box: found {rate(cut):.2f} (n {len(cut)})")
print("wrote", labkit.write_run(LAB, "policies", rows, {
    "question": "Which text lines does each geometry policy keep readable for a text probe?",
    "workload": {"configuration": "4 page sizes, 4 glyph heights, 3 places, 2 seeds, 3 policies, S 336, P 14"},
    "aggregated_metrics": {"cells": summary, "kept_text_by_patches": bins, "cut_text_found": rate(cut)},
    "known_limitations": ["the probe is one patch projection and an MLP, not a VLM", "random bitmaps, not a script",
                          "where the text sits is chosen by the design, not sampled from documents"]}))
