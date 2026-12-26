"""One decode step of the MoE candidate, and the term that binds it. You write this file."""
from __future__ import annotations

import numpy as np

TERMS = ("base", "expert", "inter", "intra")


def expert_seconds(cluster, calls: np.ndarray, expert_params: int, weight_bytes: float) -> float:
    """Expert compute time of one layer: the slowest device.

    calls: [devices, experts], token-expert calls run by each device. A device reads the weights of an
    expert once per step, and only if at least one token calls it. A device's time is the larger of
    its FLOP time and its weight-read time. One call costs 2 FLOPs per parameter.
    """
    raise NotImplementedError("HINT: resident, selected and executed experts are three different counts.")


def step_seconds(per_layer: dict[str, float], outside_s: float, layers: int, overlap: bool) -> float:
    """TPOT bound for one step. per_layer has the TERMS, in seconds for one MoE layer.

    Without overlap a layer takes the sum of its terms. With perfect overlap it takes the larger of
    compute (base + expert) and network (inter + intra). outside_s is added once.
    """
    raise NotImplementedError("HINT: overlap hides the smaller side, it does not remove the larger one.")


def binding_term(per_layer: dict[str, float]) -> str:
    """The largest of the TERMS; the earlier one wins a tie."""
    raise NotImplementedError("HINT: compare like with like: seconds of one layer.")


def network_bound(per_layer: dict[str, float]) -> bool:
    """True when inter + intra exceeds base + expert."""
    raise NotImplementedError("HINT: both tiers are network.")
