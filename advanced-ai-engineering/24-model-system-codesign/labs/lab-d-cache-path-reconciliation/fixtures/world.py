"""Provided. Models, the memory plan, and SYNTHETIC run records.

runs.json was generated for this lab. It is not output of vLLM and does not copy its log format.
Replace it with records from your own runtime if you can.
"""
from __future__ import annotations

import json
import pathlib

GIB = 2**30
# Fields from README Lessons 24.1 and 24.2.
MODELS = {
    "qwen2.5-72b": {"layers": 80, "num_kv_heads": 8, "head_dim": 128, "weight_bytes": 145_412_407_296},
    "qwen2.5-7b": {"layers": 28, "num_kv_heads": 4, "head_dim": 128, "weight_bytes": 2 * 7_615_616_512},
    "deepseek-v3": {"layers": 61, "num_kv_heads": 128, "head_dim": 128, "weight_bytes": 688_574_839_360,
                    "kv_lora_rank": 512, "qk_rope_head_dim": 64},
}


def load_runs() -> list[dict]:
    """Each record: name, model, tp, block_size, max_model_len, kv_dtype_bytes (as configured),
    usable_gib_per_gpu (the plan: weights plus KV), and what the run reported for ONE rank:
    available_kv_bytes, num_blocks, max_concurrency."""
    return json.loads((pathlib.Path(__file__).parent / "runs.json").read_text(encoding="utf-8"))


def planned_kv_bytes(run: dict) -> int:
    """The plan for one rank: usable memory minus an even share of the weights."""
    return int(run["usable_gib_per_gpu"] * GIB) - MODELS[run["model"]]["weight_bytes"] // run["tp"]
