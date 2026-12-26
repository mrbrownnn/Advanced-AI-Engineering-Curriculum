"""Lab D: predict blocks and concurrency for each SYNTHETIC run record, then explain the residual.

    python experiments/run_reconcile.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB.parent / "_shared"), str(LAB / "fixtures")]
import labkit  # noqa: E402

labkit.use_impl(LAB)
from pages import (PageSpec, achieved_concurrency, block_bytes, latent_spec, max_concurrency, num_blocks,  # noqa: E402
                   reconcile, uniform_spec)
from world import MODELS, load_runs, planned_kv_bytes  # noqa: E402

rows = []
for run in load_runs():
    model = MODELS[run["model"]]
    args = run["block_size"], run["kv_dtype_bytes"]
    if "kv_lora_rank" in model:
        # BREAK: the uniform formula with the config's KV heads, split over the ranks.
        uniform = PageSpec(model["num_kv_heads"] // run["tp"], model["head_dim"], model["head_dim"], args[1], args[0])
        specs = {"latent": latent_spec(model, *args), "uniform (wrong)": uniform}
    else:
        specs = {"uniform": uniform_spec(model, run["tp"], *args)}
    for label, spec in specs.items():
        size = block_bytes(spec, model["layers"])
        r = reconcile(planned_kv_bytes(run), run["available_kv_bytes"], size, run["num_blocks"])
        row = {"run": run["name"], "model": run["model"], "tp": run["tp"], "block_size": run["block_size"],
               "max_model_len": run["max_model_len"], "spec": label, "block_bytes": size, "reported": run["num_blocks"], **r,
               "group_KiB_per_token": size * run["tp"] / run["block_size"] / 1024,
               "implied_block_bytes": run["available_kv_bytes"] / run["num_blocks"],
               "concurrency_from_measured_memory":
                   max_concurrency(num_blocks(run["available_kv_bytes"], size), run["block_size"], run["max_model_len"]),
               "reported_concurrency": run["max_concurrency"]}
        rows.append(row)
        print({k: round(v, 2) if isinstance(v, float) else v for k, v in row.items()})

# max_model_len changes the capacity number, not what a workload achieves.
rng = np.random.default_rng(0)
lengths = [int(min(8192, max(1, x))) for x in rng.lognormal(np.log(2400) - 0.32, 0.8, 4000)]
capacity = {}
for run in load_runs():
    if run["name"] in ("r5", "r6"):
        capacity[run["name"]] = {"max_model_len": run["max_model_len"], "reported": run["max_concurrency"],
                                 "achieved": achieved_concurrency(run["num_blocks"], run["block_size"], lengths)}
print("reported versus achieved:", capacity)
path = labkit.write_run(LAB, "reconcile", rows, {
    "question": "Is the gap between predicted and reported blocks explained by measured KV memory?",
    "workload": {"records": "fixtures/runs.json, synthetic", "chat_lengths": "lognormal, mean 2400, cut at 8192"},
    "aggregated_metrics": {"unexplained": {f"{r['run']} {r['spec']}": r["unexplained"] for r in rows},
                           "reported_versus_achieved": capacity},
    "known_limitations": ["the records are synthetic; nothing here was logged by a real runtime"]})
print(f"wrote {len(rows)} rows to {path}")
