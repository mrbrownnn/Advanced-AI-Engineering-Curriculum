"""Lab C experiment 1: seven probe types and Winoground-style items, with a text-only control.

    python experiments/run_probes.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from probes import (choice_accuracy, count_captions, false_caption, full_caption, negation_captions,  # noqa: E402
                    wilson, winoground)
from text_lm import caption_lm  # noqa: E402
from toy_clip import load, preprocess, unit  # noqa: E402
from toy_world import group, pair, place_pair, render  # noqa: E402

N = 600
rng = np.random.default_rng(300)
lm = caption_lm()
models = {c: load(c) for c in "ab"}
scenes = [pair(rng) for _ in range(N)]
raw = np.stack([render(o, rng, 20) for o, _ in scenes])
sizes = rng.integers(2, 6, N)
groups = [group(rng, n) for n in sizes]
raw_groups = np.stack([render(g, rng, 20) for g in groups])
true = [full_caption(a, b, r) for (a, b), r in scenes]

probes = {}
for kind in ("swap_order", "swap_attribute", "replace_object", "replace_attribute", "replace_relation", "add_object"):
    probes[kind] = raw, true, [false_caption(kind, a, b, r, rng) for (a, b), r in scenes]
probes["count"] = raw_groups, *map(list, zip(*[count_captions(g[0], len(g), rng) for g in groups]))
probes["negation"] = raw, *map(list, zip(*[negation_captions(a, b, rng) for (a, b), _ in scenes]))
# An implausible template: the false caption is a random order of the true words.
probes["BREAK shuffled words"] = raw, true, [" ".join(rng.permutation(t.split())) for t in true]

rows, table = [], {}


def cell(p):
    low, high = wilson(p, N)
    return {"accuracy": p, "wilson95": [low, high]}


print(f"{N} items per probe, chance 0.5, Wilson 95%")
print(f"{'':22s}{'encoder a':>24s}{'encoder b':>24s}{'text-only LM':>24s}{'a, other image':>24s}")
for kind, (images, good, bad) in probes.items():
    r = {}
    for c, m in models.items():
        u, g, b = unit(m.image(preprocess(images))), unit(m.text(good)), unit(m.text(bad))
        r[f"encoder {c}"] = cell(choice_accuracy((u * g).sum(1), (u * b).sum(1)))
        if c == "a":
            wrong = np.roll(u, 1, axis=0)                  # every item gets the image of another item
            other = cell(choice_accuracy((wrong * g).sum(1), (wrong * b).sum(1)))
    r["text-only LM"] = cell(choice_accuracy(lm.score(good), lm.score(bad)))
    r["encoder a, other image"] = other
    table[kind] = r
    rows += [{"probe": kind, "scorer": k, **v} for k, v in r.items()]
    print(f"{kind:22s}" + "".join(f"{v['accuracy']:8.3f} [{v['wilson95'][0]:.3f}, {v['wilson95'][1]:.3f}]"
                                  .rjust(24) for v in r.values()))

print("\nper true count, encoder a and LM")
u, g, b = (unit(models["a"].image(preprocess(raw_groups))), *(unit(models["a"].text(t)) for t in probes["count"][1:]))
for n in range(2, 6):
    i = sizes == n
    e = choice_accuracy((u * g).sum(1)[i], (u * b).sum(1)[i])
    t = choice_accuracy(lm.score(probes["count"][1])[i], lm.score(probes["count"][2])[i])
    table[f"count {n}"] = {"items": int(i.sum()), "encoder a": e, "text-only LM": t}
    print(f"  {n}: {i.sum()} items, encoder {e:.3f}, LM {t:.3f}")

print("\nWinoground-style items (two images, two captions); chance 0.250 / 0.250 / 0.167")
for kind in ("swap_order", "swap_attribute"):
    second = []
    for (a, b), r in scenes:
        x, y = (a.shape, a.colour), (b.shape, b.colour)
        x, y = (y, x) if kind == "swap_order" else ((x[0], y[1]), (y[0], x[1]))
        second.append(place_pair(x, y, r, rng))
    raw2 = np.stack([render(o, rng, 20) for o in second])
    for c, m in models.items():
        im = np.stack([unit(m.image(preprocess(x))) for x in (raw, raw2)])
        tx = np.stack([unit(m.text(t)) for t in (true, probes[kind][2])])
        w = winoground(np.einsum("cnd,ind->nci", tx, im))
        table[f"winoground {kind} {c}"] = w
        rows.append({"probe": f"winoground {kind}", "scorer": f"encoder {c}", **w})
        print(f"  {kind:15s} encoder {c}: text {w['text']:.3f}  image {w['image']:.3f}  group {w['group']:.3f}")

print("wrote", labkit.write_run(LAB, "probes", rows, {
    "question": "Which caption changes does the pooled dual encoder notice, and which could be solved without an image?",
    "workload": {"configuration": f"{N} drawn items per probe, toy checkpoints a and b, bigram LM of 20000 captions"},
    "aggregated_metrics": table,
    "confidence": {"method": "Wilson score interval over items", "confidence_level": 0.95, "intervals": "wilson95"},
    "known_limitations": ["toy encoder on drawn shapes", "a bigram LM is a weak text-only baseline",
                          "probe items share the same images across types"]}))
