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
    raise NotImplementedError("HINT: One hashable key per queue.")


def verdict(base: dict, candidate: dict, thresholds: dict) -> dict:
    """Apply the rule to two sim.summarize() results from the SAME request trace.

    Supported only if all hold:
      eta_positions gain (candidate - base) >= thresholds["min_eta_gain"]
      1 - candidate throughput / base throughput <= thresholds["max_throughput_loss"]
      candidate ttft_p99_ms <= base ttft_p99_ms
    Returns {"supported": bool, "failed": [names among "eta", "throughput", "ttft_p99"]}.
    """
    raise NotImplementedError("HINT: All three conditions must hold; report the ones that fail.")
