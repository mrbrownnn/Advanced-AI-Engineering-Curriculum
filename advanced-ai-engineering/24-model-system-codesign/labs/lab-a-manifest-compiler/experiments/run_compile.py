"""Lab A experiment 1: compile every config at every context and TP degree.

    python experiments/run_compile.py
"""
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB.parent / "_shared"), str(LAB / "fixtures")]
import labkit  # noqa: E402

labkit.use_impl(LAB)
from manifest import (MappingError, RepresentationError, kv_batch, kv_bytes, mha_counterfactual,  # noqa: E402
                      parameter_table, physical_kv_bytes, uniform_kv_bytes)
from world import GIB, USABLE_GIB_PER_GPU, load  # noqa: E402

q72 = load("qwen2.5-72b")
CONFIGS = {"qwen2.5-72b": q72, "72b-mha-counterfactual": mha_counterfactual(q72),
           "qwen2.5-7b": load("qwen2.5-7b"), "deepseek-v3": load("deepseek-v3")}
rows, summary = [], {}
for name, cfg in CONFIGS.items():
    total = sum(parameter_table(cfg).values())
    weights = cfg.get("_stored_bytes") or total * cfg["bytes_per_parameter"]
    published = cfg.get("_published_parameters")
    summary[name] = {"parameters": total, "difference_from_published": None if published is None else total - published,
                     "weights_GB": weights / 1e9, "weights_GiB": weights / GIB, "kv_KiB_per_token": kv_bytes(cfg) / 1024}
    print(f"{name}: {total:,} parameters, {weights / 1e9:.2f} GB = {weights / GIB:.2f} GiB, "
          f"{kv_bytes(cfg) / 1024:.3f} KiB/token, published difference {summary[name]['difference_from_published']}")
    for tp in (4, 8, 16):
        for dtype in (1, 2):
            try:
                physical, note = physical_kv_bytes(cfg, tp, dtype), ""
            except MappingError as e:
                physical, note = None, str(e)
            for context in (2048, 8192, 32768):
                # The capacity screen uses logical 2-byte state, as in Lesson 24.2.
                batch = kv_batch(cfg, context, tp * USABLE_GIB_PER_GPU * GIB, weights)
                rows.append({"config": name, "tp": tp, "dtype_bytes": dtype, "context": context,
                             "logical_kv_bytes": kv_bytes(cfg, dtype), "physical_kv_bytes": physical,
                             "screen_batch_logical_2_bytes": batch, "note": note})

ratios = {}
for context in (2048, 8192, 32768):
    gqa, mha = (kv_batch(CONFIGS[c], context, 8 * USABLE_GIB_PER_GPU * GIB) for c in list(CONFIGS)[:2])
    ratios[context] = {"gqa": gqa, "mha": mha, "capacity_ratio": gqa / mha if mha else None}
    print(f"S={context}: B_KV gqa {gqa}, mha {mha}, ratio {ratios[context]['capacity_ratio']}  (logical KV ratio 8)")
try:
    refusal = f"NOT REFUSED: {uniform_kv_bytes(CONFIGS['deepseek-v3'])} bytes/token"
except RepresentationError as e:
    refusal = f"refused: {e}"
print("deepseek-v3 through the GQA path ->", refusal)
path = labkit.write_run(LAB, "compile", rows, {
    "question": "Does the compiler reproduce the published totals, and does capacity scale with the KV ratio?",
    "workload": {"usable_GiB_per_gpu": USABLE_GIB_PER_GPU, "note": "assumed device memory"},
    "aggregated_metrics": {"configs": summary, "mha_vs_gqa_8_gpus": ratios, "break_gqa_path": refusal},
    "known_limitations": ["logical KV and even sharding; page rounding is Lab D",
                          "the MHA counterfactual has no trained weights, so nothing here speaks about its quality"]})
print(f"wrote {len(rows)} rows to {path}")
