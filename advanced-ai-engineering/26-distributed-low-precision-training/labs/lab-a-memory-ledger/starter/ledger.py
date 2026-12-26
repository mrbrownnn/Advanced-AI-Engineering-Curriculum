"""The training memory ledger (Lessons 26.1 and 26.2). You write the TODOs.

Memory is bytes per rank. psi is a parameter count. Assume ideal partitioning unless a
docstring says otherwise.
"""
from __future__ import annotations

import math

from config import Event, Model, Plan


def persistent_bytes(psi: float, n: int, strategy: str) -> float:
    """Resident parameters + gradients + Adam state, 16 bytes per parameter in total.

    strategy: "ddp" (nothing sharded), "zero1", "zero2" or "zero3".
    """
    raise NotImplementedError("HINT: split 16 into 2 + 2 + 12. Which parts does each stage divide by n?")


def step_volume_bytes(psi: float, strategy: str, bytes_per_element: int = 2) -> float:
    """Bytes communicated per rank per step in ZeRO's element-volume model. DDP counts like zero1."""
    raise NotImplementedError("HINT: Lesson 26.1 gives the volume in elements. One stage also moves parameters.")


def shard_elements(shapes: list[tuple[int, ...]], n: int, api: str) -> int:
    """Elements one rank stores for ONE wrap group with these parameter shapes, with padding.

    "fsdp1": all parameters are flattened into one tensor, which is padded to a multiple of n.
    "fsdp2": each parameter is split along dimension 0, and each is padded to a multiple of n rows.
    """
    raise NotImplementedError("HINT: padding is a ceiling. The two layouts differ in what gets rounded up, and how often.")


def layer_activation_bytes(s: int, b: int, h: int, a: int, t: int, policy: str) -> float:
    """Bytes one layer keeps from forward to backward (the 16-bit formulas in Lesson 26.2).

    s: tokens, b: sequences, h: hidden width, a: heads, t: TP+SP degree. TP+SP is on, so t
    divides every policy, also "full".
    """
    raise NotImplementedError("HINT: expand sbh(34 + 5as/h). Which term does each policy keep?")


def replayed_flops(s: int, b: int, h: int, policy: str) -> float:
    """Extra forward FLOPs per layer, summed over TP ranks. Count matrix products only.

    A product [m, k] x [k, n] costs 2mkn. The layer has four h x h projections (Q, K, V, out),
    an MLP h -> 4h -> h, the scores Q K^T, and scores x V. "selective" replays the last two.
    """
    raise NotImplementedError("HINT: write the shape of each product first. Which ones contain s twice?")


def peak_ledger(model: Model, plan: Plan) -> dict[str, float]:
    """Predicted peak, as separate terms. The predicted peak is the sum of the values.

    persistent  as in persistent_bytes (no padding)
    activation  everything kept, for all layers and all in-flight microbatches
    recompute   what the policy did not keep, for the one layer being replayed
    gather      full 2-byte parameters of the largest wrap group; only zero3 has this
    workspace   plan.workspace
    """
    raise NotImplementedError("HINT: ask of each term: how many copies are alive at the worst moment?")


def peak_snapshot(events: list[Event]) -> tuple[float, dict[str, float]]:
    """(peak live bytes, live bytes per tag at that moment). First moment wins a tie.

    Leave out tags with nothing alive. A "free" event names only the id.
    """
    raise NotImplementedError("HINT: replay the events with a dictionary of what is alive. The parts must sum to the peak.")


def largest_fitting_seq(peak_of_seq, capacity: float, step: int = 256, limit: int = 131072) -> int:
    """Largest multiple of `step`, up to `limit`, whose peak is <= capacity. 0 if none fits.

    peak_of_seq(seq) returns bytes and never decreases with seq. Call it at most 20 times.
    """
    raise NotImplementedError("HINT: the peak is monotone in seq, so you do not need to try all 512 lengths.")
