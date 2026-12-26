"""Provided. Pinned configs and the synthetic service of README sections 04 and 08."""
from __future__ import annotations

import json
import pathlib

CONFIGS = pathlib.Path(__file__).resolve().parent / "configs"
GIB = 2**30


def load(name: str) -> dict:
    return json.loads((CONFIGS / f"{name}.json").read_text(encoding="utf-8"))


# ASSUMED device numbers, not measurements of any GPU.
USABLE_GIB_PER_GPU = 68      # for weights plus KV
FLOPS_PER_S = 6.4e15         # attainable compute of one 8-GPU replica
HBM_BYTES_PER_S = 24e12      # attainable memory bandwidth of one 8-GPU replica

# Workload contract. Section 08: 70% chat and 30% documents, with these mean lengths.
# The lognormal shape, the output lengths and the tolerances are choices of this lab.
WORKLOAD = {
    "version": "chat-docs-1",
    "rate_per_s": 5.0,
    "classes": {
        "chat": {"share": 0.7, "mean_prompt": 2100, "sigma_prompt": 0.8, "mean_output": 300, "sigma_output": 0.6},
        "documents": {"share": 0.3, "mean_prompt": 13200, "sigma_prompt": 0.5, "mean_output": 300, "sigma_output": 0.6},
    },
}
LENGTH_TOLERANCE = 0.05      # largest allowed gap between two length CDFs

GATE = {
    "version": "gate-1",
    "quality_margins": {"aggregate": 1.0, "long_context": 1.0},          # points
    "latency_limits": {"chat_p95_ttft_s": 0.8, "chat_p95_tpot_s": 0.040,
                       "documents_p95_ttft_s": 6.0, "documents_p95_tpot_s": 0.060},
    "max_failure_rate": 0.01,
}
