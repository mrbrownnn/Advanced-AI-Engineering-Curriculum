"""Lab B experiment 1: rank plans by summed communication and by critical-path step time. SIMULATED.

    python experiments/run_configs.py
"""
import pathlib
import sys
from dataclasses import asdict, replace

from scipy.stats import kendalltau

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from compose import Config, World, run_step  # noqa: E402

CONFIGS = [Config(64 // tp // pp, tp, pp, inner, b) for tp in (1, 2, 4, 8) for pp in (1, 2, 4, 8)
           for inner in (True, False) for b in (1, 4, 16)]
CALM = World()
WORLDS = {"calm (control)": CALM, "slow links between nodes": replace(CALM, slow=(1e-5, 25e9)),
          "slow last stage": replace(CALM, slow_stage=1.25), "late parameter": replace(CALM, late_parameter=True),
          "costly launch": replace(CALM, fast=(2e-3, 200e9), slow=(2e-3, 200e9)),
          "all but launch": replace(CALM, slow=(1e-5, 25e9), slow_stage=1.25, late_parameter=True)}


def show(c):
    return f"dp{c.dp} tp{c.tp} pp{c.pp} {'tp' if c.tp_inner else 'dp'}-inner b{c.buckets}"


rows, summary = [], {}
for world, w in WORLDS.items():
    runs = [(c, run_step(c, w)) for c in CONFIGS]
    rows += [{"world": world, **asdict(c), **r} for c, r in runs]
    by_comm = min(runs, key=lambda x: x[1]["aggregate_comm"])
    by_step = min(runs, key=lambda x: x[1]["step"])
    tau = float(kendalltau([r["aggregate_comm"] for _, r in runs], [r["step"] for _, r in runs])[0])
    # A narrower question: keep the mesh and change only the bucket count.
    meshes = {}
    for c, r in runs:
        if c.dp > 1:
            meshes.setdefault((c.dp, c.tp, c.pp, c.tp_inner), []).append((r["aggregate_comm"], r["step"], c.buckets))
    differ = sum(min(v)[2] != min(v, key=lambda x: x[1])[2] for v in meshes.values())
    summary[world] = {
        "least_comm": show(by_comm[0]), "least_comm_step": by_comm[1]["step"], "fastest": show(by_step[0]),
        "fastest_step": by_step[1]["step"], "fastest_comm": by_step[1]["aggregate_comm"],
        "least_comm_comm": by_comm[1]["aggregate_comm"], "kendall_tau": tau,
        "bucket_choice_differs": f"{differ} of {len(meshes)} meshes"}
    s = summary[world]
    print(f"{world:26s} tau {tau:+.2f}\n    least communication {s['least_comm']:28s} comm {s['least_comm_comm']:.3f} s  "
          f"step {s['least_comm_step']:.3f} s\n    fastest step        {s['fastest']:28s} comm {s['fastest_comm']:.3f} s  "
          f"step {s['fastest_step']:.3f} s\n    bucket count chosen by the two rules differs in {s['bucket_choice_differs']}")
path = labkit.write_run(LAB, "configs", rows, {
    "question": "Does the plan with the least summed communication also have the fastest step?",
    "workload": {"configuration": f"{len(CONFIGS)} plans for 64 ranks, 8 per node; synthetic World"},
    "aggregated_metrics": summary,
    "known_limitations": ["simulated times", "memory is not checked: many plans would not fit (use Lab A)",
                          "a control world is included, so a difference there is not caused by the named troubles"]})
print(f"wrote {len(rows)} rows to {path}")
