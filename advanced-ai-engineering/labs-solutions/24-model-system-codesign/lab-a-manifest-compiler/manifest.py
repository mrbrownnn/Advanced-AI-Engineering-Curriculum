"""Reference: config to labeled resource vector (Lessons 24.1 and 24.2)."""
from __future__ import annotations

from dataclasses import dataclass

VALUE_CLASSES = ("logical", "analytical bound", "measured", "hypothesis")


class RepresentationError(ValueError):
    """This formula does not describe the state this config retains."""


class MappingError(ValueError):
    """This mapping is impossible, or the README gives no rule for it."""


@dataclass(frozen=True)
class Entry:
    name: str
    value: float
    unit: str
    value_class: str
    boundary: str


def is_mla(cfg: dict) -> bool:
    return bool(cfg.get("kv_lora_rank"))


def _head_dim(cfg):
    return cfg["hidden_size"] // cfg["num_attention_heads"]


def _uniform_only(cfg):
    if is_mla(cfg):
        raise RepresentationError(
            "kv_lora_rank is set: the cache holds one latent and one RoPE key per layer, not per-head K and V")


def parameter_table(cfg: dict) -> dict[str, int]:
    d, layers, vocab = cfg["hidden_size"], cfg["num_hidden_layers"], cfg["vocab_size"]
    embed = {"embedding": vocab * d, "lm_head": 0 if cfg["tie_word_embeddings"] else vocab * d}
    if not is_mla(cfg):
        kv_width = cfg["num_key_value_heads"] * _head_dim(cfg)
        return {"attention": layers * (2 * d * d + 2 * d * kv_width),
                "qkv_bias": layers * (d + 2 * kv_width) if cfg["qkv_bias"] else 0,
                "mlp": layers * 3 * d * cfg["intermediate_size"],
                "norms": layers * 2 * d + d, **embed}
    heads, q, c = cfg["num_attention_heads"], cfg["q_lora_rank"], cfg["kv_lora_rank"]
    rope, nope, v = cfg["qk_rope_head_dim"], cfg["qk_nope_head_dim"], cfg["v_head_dim"]
    attention = d * q + q * heads * (nope + rope) + d * (c + rope) + c * heads * (nope + v) + heads * v * d
    dense = cfg["first_k_dense_replace"]
    moe, expert = layers - dense, 3 * d * cfg["moe_intermediate_size"]
    routed = cfg["n_routed_experts"]
    return {"attention": layers * attention, "dense_mlp": dense * 3 * d * cfg["intermediate_size"],
            "routed_experts": moe * routed * expert, "shared_experts": moe * cfg["n_shared_experts"] * expert,
            "router": moe * routed * (d + 1), "norms": layers * (2 * d + q + c) + d, **embed}


def matmul_parameters(cfg: dict) -> int:
    _uniform_only(cfg)
    table = parameter_table(cfg)
    # A tied head is still a matrix product.
    return table["attention"] + table["mlp"] + cfg["vocab_size"] * cfg["hidden_size"]


def mha_counterfactual(cfg: dict) -> dict:
    _uniform_only(cfg)
    out = {k: v for k, v in cfg.items() if k != "_published_parameters"}
    out["num_key_value_heads"] = cfg["num_attention_heads"]
    out["_source"] = "counterfactual: no trained weights exist"
    return out


def uniform_kv_bytes(cfg: dict, dtype_bytes: int = 2) -> int:
    _uniform_only(cfg)
    return 2 * cfg["num_hidden_layers"] * cfg["num_key_value_heads"] * _head_dim(cfg) * dtype_bytes


def kv_bytes(cfg: dict, dtype_bytes: int = 2) -> int:
    if is_mla(cfg):
        return cfg["num_hidden_layers"] * (cfg["kv_lora_rank"] + cfg["qk_rope_head_dim"]) * dtype_bytes
    return uniform_kv_bytes(cfg, dtype_bytes)


def physical_kv_bytes(cfg: dict, tp: int, dtype_bytes: int = 2) -> int:
    if is_mla(cfg):
        if tp == 1:
            return kv_bytes(cfg, dtype_bytes)
        raise MappingError("no TP rule for the MLA latent in the README")
    kv, q = cfg["num_key_value_heads"], cfg["num_attention_heads"]
    if q % tp:
        raise MappingError(f"{q} query heads do not divide over {tp} ranks")
    if (kv % tp if kv >= tp else tp % kv):
        raise MappingError(f"{kv} KV heads can be neither split nor copied evenly over {tp} ranks")
    return uniform_kv_bytes(cfg, dtype_bytes) // kv * max(1, kv // tp) * tp


def decode_flops(cfg: dict, context: int) -> int:
    return 2 * matmul_parameters(cfg) + 4 * cfg["hidden_size"] * context * cfg["num_hidden_layers"]


def _weight_bytes(cfg):
    if not cfg["bytes_per_parameter"]:
        raise ValueError("mixed-dtype checkpoint: pass the stored byte count")
    return sum(parameter_table(cfg).values()) * cfg["bytes_per_parameter"]


def kv_batch(cfg: dict, context: int, usable_bytes: int, weight_bytes: int | None = None) -> int:
    weights = _weight_bytes(cfg) if weight_bytes is None else weight_bytes
    return max(0, (usable_bytes - weights) // (context * kv_bytes(cfg)))


def resource_vector(cfg: dict, context: int, batch: int, flops_per_s: float, hbm_bytes_per_s: float) -> list[Entry]:
    _uniform_only(cfg)
    k, weights, flops = kv_bytes(cfg), _weight_bytes(cfg), decode_flops(cfg, context)
    step_bytes, step_flops = weights + batch * context * k, batch * flops
    t_mem, t_comp = step_bytes / hbm_bytes_per_s, step_flops / flops_per_s
    step = "one decode step, one replica, no communication or scheduler time"
    return [Entry("parameters", sum(parameter_table(cfg).values()), "parameters", "logical", "whole model"),
            Entry("weight_bytes", weights, "bytes", "logical", "whole model, payload only"),
            Entry("kv_bytes_per_token", k, "bytes/token", "logical", "all layers, before TP and pages"),
            Entry("state_bytes_per_request", context * k, "bytes", "logical", f"{context} retained tokens"),
            Entry("decode_flops_per_token", flops, "FLOPs", "logical", f"{context} retained tokens"),
            Entry("step_hbm_bytes", step_bytes, "bytes", "logical", step),
            Entry("step_flops", step_flops, "FLOPs", "logical", step),
            Entry("step_time_memory_s", t_mem, "s", "analytical bound", step),
            Entry("step_time_compute_s", t_comp, "s", "analytical bound", step),
            Entry("step_time_bound_s", max(t_mem, t_comp), "s", "analytical bound", step)]
