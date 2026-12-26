"""Lab C experiment 2: a tiny real training run per recipe, with and without an ASSUMED drift.

    python experiments/run_training.py
"""
import pathlib
import sys
from dataclasses import replace

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from formats import BF16, E4M3  # noqa: E402
from recipes import RECIPES, Recipe, train  # noqa: E402

STEPS, GROWTH = 1600, 1 / 120
# Pre-declared rejection boundary. Change it in report.md section 2 first, then here.
LOSS_GAP, ZEROED = 0.05, 0.10       # loss above BF16 at the same step; share of zeroed inputs

E4 = RECIPES["E4M3 current"]
ISLANDS = {"E4M3, output layer in E4M3 too": replace(E4, head_island=False),
           "E4M3, master weights in BF16": replace(E4, master=BF16),
           "E4M3, master weights in E4M3": replace(E4, master=E4M3),
           "BF16, gradients summed in E4M3": Recipe(accumulator=E4M3)}


def first(rows, test):
    """First step after 100 at which the test holds twice in a row, or on the last row. None if never."""
    hits = [test(r) for r in rows]
    for i, r in enumerate(rows):
        if r["step"] >= 100 and hits[i] and (i + 1 == len(rows) or hits[i + 1]):
            return r["step"]
    return None


rows, summary = [], {}
for world, growth, arms in (("no drift", 0.0, {**RECIPES, **ISLANDS}), ("drift", GROWTH, RECIPES)):
    base = {r["step"]: r["loss"] for r in train(RECIPES["BF16 reference"], STEPS, growth)}
    for name, recipe in arms.items():
        run = train(recipe, STEPS, growth)
        rows += [{"world": world, "recipe": name, **r, "gap": r["loss"] - base[r["step"]]} for r in run]
        loss = first(run, lambda r: r["loss"] - base[r["step"]] > LOSS_GAP)
        warn = first(run, lambda r: r["zeroed_x"] > ZEROED)
        at = {s: next((r["loss"] for r in run if r["step"] == s), None) for s in (400, 800, 1200, 1600)}
        summary[f"{world} / {name}"] = {"loss_at": at, "loss_boundary_step": loss, "zeroed_boundary_step": warn}
        text = "  ".join("  gone" if v is None else f"{v:6.3f}" for v in at.values())
        print(f"{world:8s} {name:31s} loss at 400/800/1200/1600: {text}   loss boundary at {loss}, zeroed boundary at {warn}")
path = labkit.write_run(LAB, "training", rows, {
    "question": "Does a short stable run rule out a late failure, and which signal warns first?",
    "workload": {"configuration": f"64-64-1 ReLU network, {STEPS} steps, junk feature 4 exp(step/120) under drift"},
    "aggregated_metrics": summary,
    "known_limitations": ["one seed, one tiny network", "the drift is injected, so its existence is an assumption",
                          "emulated formats, no hardware runtime"]})
print(f"wrote {len(rows)} rows to {path}")
