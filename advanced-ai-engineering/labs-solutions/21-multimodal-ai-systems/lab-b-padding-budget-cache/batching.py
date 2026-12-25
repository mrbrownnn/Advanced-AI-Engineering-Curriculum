"""Batching policies and the pre-registered decision rule (CLM-017).

A request (from sim.py) is a dict with "modality" ("text" | "image" | "multi"),
"positions" (decoder-visible, text included) and "crops" (encoder crops, 0 for text).
"""
from __future__ import annotations

LENGTH_EDGES = (2000, 4000, 8000)


def bucket_key(request: dict, policy: str):
    """Queue a request joins. Requests are batched only within one queue.

    "global": one queue. "modality": one queue per modality.
    "modality_length": per modality and length class, where the class is the number of
    LENGTH_EDGES that are strictly below request["positions"].
    Any other policy raises ValueError. Keys must be hashable and sortable.
    """
    if policy == "global":
        return ("all",)
    if policy == "modality":
        return (request["modality"],)
    if policy == "modality_length":
        return (request["modality"], sum(request["positions"] > e for e in LENGTH_EDGES))
    raise ValueError(f"unknown policy {policy!r}")


def verdict(base: dict, candidate: dict, thresholds: dict) -> dict:
    """Apply the rule to two sim.summarize() results from the SAME request trace.

    Supported only if all hold:
      eta_positions gain (candidate - base) >= thresholds["min_eta_gain"]
      1 - candidate throughput / base throughput <= thresholds["max_throughput_loss"]
      candidate ttft_p99_ms <= base ttft_p99_ms
    Returns {"supported": bool, "failed": [names among "eta", "throughput", "ttft_p99"]}.
    """
    failed = []
    if candidate["eta_positions"] - base["eta_positions"] < thresholds["min_eta_gain"]:
        failed.append("eta")
    if 1 - candidate["throughput_rps"] / base["throughput_rps"] > thresholds["max_throughput_loss"]:
        failed.append("throughput")
    if candidate["ttft_p99_ms"] > base["ttft_p99_ms"]:
        failed.append("ttft_p99")
    return {"supported": not failed, "failed": failed}
