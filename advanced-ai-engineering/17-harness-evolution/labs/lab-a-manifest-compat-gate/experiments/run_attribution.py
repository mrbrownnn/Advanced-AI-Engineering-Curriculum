"""Seeded changes -> replay -> verdict. Measures where attribution works and fails."""
from __future__ import annotations

import pathlib
import sys
import time

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
import attribution as at  # noqa: E402
import manifest as mf  # noqa: E402
from world import BASELINE, World  # noqa: E402

NEW = {"model": "synth-b-20260301", "params": {"temperature": 0.2}, "system_prompt": "prompt-B",
       "schema": "order_v4", "parser": "parser-2"}


def manifest_for(fields) -> dict:
    return {**BASELINE, **{f: NEW[f] for f in fields}}


def run_case(changed, world_kwargs, items, seed):
    world = World(seed=seed, **world_kwargs)
    recorded = world.replay(BASELINE, items)
    cells = {c: world.replay(manifest_for(c), items)
             for c in at.required_cells(list(changed))}
    return at.attribute(list(changed), cells, recorded)


def main():
    rows = []
    reps = 40
    start = time.perf_counter()
    for field in NEW:
        for effect in (0.01, 0.03, 0.10):
            for items in (200, 2000):
                for noise in (0.0, 0.02):
                    hits = {"single": 0, "no_change": 0, "unknown": 0, "interaction": 0}
                    correct = 0
                    for seed in range(reps):
                        r = run_case([field, *[f for f in NEW if f != field][:1]],
                                     {"effects": {field: effect}, "noise": noise}, items, seed)
                        hits[r["verdict"]] += 1
                        correct += r["causes"] == [field]
                    rows.append({"kind": "one_seeded", "field": field, "effect": effect,
                                 "items": items, "noise": noise, "localized": correct / reps,
                                 "verdicts": hits})
    scenarios = {
        "joint_interaction": {"effects": {"model": 0.01, "system_prompt": 0.01},
                              "interactions": {("model", "system_prompt"): 0.24}},
    }
    for name, kw in scenarios.items():
        r = run_case(["model", "system_prompt"], kw, 200, 17)
        rows.append({"kind": name, "verdict": r["verdict"], "causes": r["causes"],
                     "interaction": r["interaction"]})
    # The provider moves after the baseline was recorded; the local manifest is complete.
    world = World(seed=17)
    recorded = world.replay(BASELINE, 200)
    world.drift = 0.10
    changed = ["model"]
    cells = {c: world.replay(manifest_for(c), 200) for c in at.required_cells(changed)}
    r = at.attribute(changed, cells, recorded)
    rows.append({"kind": "unlogged_drift", "verdict": r["verdict"], "causes": r["causes"],
                 "digest_unchanged_for_baseline": mf.digest(BASELINE) == mf.digest(manifest_for([]))})
    elapsed = time.perf_counter() - start

    for r in rows:
        if r["kind"] == "one_seeded" and r["field"] == "model":
            print(f"effect={r['effect']:.2f} items={r['items']:5d} noise={r['noise']:.2f} "
                  f"localized={r['localized']:.2f} {r['verdicts']}")
    for r in rows:
        if r["kind"] != "one_seeded":
            print(r)
    out = labkit.write_run(LAB, "attribution", rows, {
        "question": "When does a one-field contrast localize a seeded change?",
        "workload": {"replications": reps, "tol": 0.02, "synthetic": True},
        "aggregated_metrics": {"classify_seconds": round(elapsed, 3)},
        "known_limitations": ["synthetic replay server with effects chosen by the experimenter"],
    })
    print("wrote", out)


if __name__ == "__main__":
    main()
