"""Helper for the Lab B experiments: one configuration in, one row out. SIMULATED times."""
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB.parent / "_shared"), str(LAB / "fixtures")]
import labkit  # noqa: E402

labkit.use_impl(LAB)
import numpy as np  # noqa: E402

import cluster as C  # noqa: E402
from routing import choose_experts  # noqa: E402
from step import TERMS, binding_term, expert_seconds, network_bound, step_seconds  # noqa: E402
from traffic import count_copies, imbalance, layer_seconds  # noqa: E402

LAYERS = (0, 1)      # simulated layers; the step repeats their mean over all MoE layers


def route(cl, tokens, skew, limit, layer, placement, batch=0):
    """Source device per token, serving device per call, chosen experts."""
    total = tokens * cl.devices
    chosen, allowed = choose_experts(C.router_scores(total, skew, layer, batch),
                                     C.experts_on_nodes(cl, placement), C.TOP_K, limit)
    return np.arange(total) % cl.devices, C.serving_devices(cl, placement, chosen, allowed), chosen


def measure(cl, tokens, routed, dedup=True):
    """Seconds per term for one layer, Gamma of expert calls, and slow-link copies per token."""
    source, serving, chosen = routed
    calls = np.zeros((cl.devices, C.EXPERTS), int)
    np.add.at(calls, (serving.ravel(), chosen.ravel()), 1)
    traffic = count_copies(cl, source, serving, dedup)
    seconds = layer_seconds(cl, traffic, C.WIDTH, C.DISPATCH_BYTES, C.COMBINE_BYTES)
    seconds["base"] = C.base_layer_seconds(cl, tokens)
    seconds["expert"] = expert_seconds(cl, calls, C.EXPERT_PARAMS, C.WEIGHT_BYTES)
    return seconds, imbalance(calls.sum(axis=1)), traffic.inter_send.sum() / len(source)


def summarize(cl, tokens, layers, overlap):
    """Average the measured layers into one row."""
    per = {t: float(np.mean([m[0][t] for m in layers])) for t in TERMS}
    outside = C.outside_moe_seconds(cl, tokens)
    return {**{f"{t}_ms": 1e3 * C.MOE_LAYERS * per[t] for t in TERMS}, "outside_ms": 1e3 * outside,
            "tpot_ms": 1e3 * step_seconds(per, outside, C.MOE_LAYERS, overlap), "binding": binding_term(per),
            "network_bound": network_bound(per), "gamma": float(np.mean([m[1] for m in layers])),
            "inter_copies_per_token": float(np.mean([m[2] for m in layers]))}
