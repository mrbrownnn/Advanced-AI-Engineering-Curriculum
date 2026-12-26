"""Reference: batch ceilings per resource and the screening limiter (Lesson 24.3)."""
from __future__ import annotations


def _flops_per_token(c, context):
    return c.matmul_flops_per_token + c.context_flops_per_token * context


def _network_s_per_sequence(c):
    return c.gamma * c.network_bytes_per_token / (c.gpus * c.network_bytes_per_s)


def ceilings(candidate, context: int, tpot_s: float, scheduler_cap: int) -> dict[str, int]:
    c, state = candidate, context * candidate.kv_bytes_per_token
    out = {"kv": c.kv_pool_bytes // state,
           "bandwidth": int((c.hbm_bytes_per_s * tpot_s - c.weight_bytes) // state),
           "compute": int(c.flops_per_s * tpot_s // _flops_per_token(c, context)),
           "scheduler": scheduler_cap}
    if c.network_bytes_per_token:
        out["network"] = int(tpot_s // _network_s_per_sequence(c))
    return {k: max(0, v) for k, v in out.items()}


def limiter(ceiling: dict[str, int]) -> str:
    return min(ceiling, key=ceiling.__getitem__)


def pressures(candidate, batch: int, context: int, tpot_s: float, scheduler_cap: int) -> dict[str, float]:
    c, state = candidate, batch * context * candidate.kv_bytes_per_token
    out = {"kv": state / c.kv_pool_bytes,
           "bandwidth": (c.weight_bytes + state) / (c.hbm_bytes_per_s * tpot_s),
           "compute": batch * _flops_per_token(c, context) / (c.flops_per_s * tpot_s),
           "scheduler": batch / scheduler_cap}
    if c.network_bytes_per_token:
        out["network"] = batch * _network_s_per_sequence(c) / tpot_s
    return out
