"""Compile a pinned config into a labeled resource vector (Lessons 24.1 and 24.2).

Counts are Python ints and stay exact. Bytes are bytes: convert to GB or GiB only
when you print. A config is the raw dict from fixtures/configs.
"""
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
    value_class: str     # one of VALUE_CLASSES
    boundary: str        # what the number covers, e.g. "per token, all layers, before TP"


def is_mla(cfg: dict) -> bool:
    """True if the config retains a joint latent instead of per-head K and V.

    Decide from the fields, not from the model name.
    """
    raise NotImplementedError("HINT: which config fields exist only when a latent is cached?")


def parameter_table(cfg: dict) -> dict[str, int]:
    """Parameters per term, summed over all layers. The values add up to the model total.

    Uniform attention (Qwen2): keys attention, qkv_bias, mlp, norms, embedding, lm_head.
    A tied model has lm_head == 0.

    MLA + MoE (DeepSeek-V3): keys attention, dense_mlp, routed_experts, shared_experts,
    router, norms, embedding, lm_head. All projections are bias-free. Attention per layer is
      query:  d -> q_lora_rank -> heads * (qk_nope + qk_rope)
      latent: d -> kv_lora_rank + qk_rope, then kv_lora_rank -> heads * (qk_nope + v_head)
      output: heads * v_head -> d
    plus one scale vector on each of the two latents (count these two under norms).
    Router: one score per routed expert, plus one stored bias per routed expert.
    The first first_k_dense_replace layers have a dense SwiGLU instead of experts.
    """
    raise NotImplementedError("HINT: check each term against the Lesson 24.1 worked example before you sum.")


def matmul_parameters(cfg: dict) -> int:
    """P_matmul: parameters used in a matrix product for one token. Uniform attention only."""
    raise NotImplementedError("HINT: which tensors are looked up, added or scaled instead of multiplied?")


def mha_counterfactual(cfg: dict) -> dict:
    """The same config with one KV head per query head. Do not modify the input.

    The result is not a trained model, so drop "_published_parameters".
    """
    raise NotImplementedError("HINT: one field changes. Everything else must follow from the formulas.")


def uniform_kv_bytes(cfg: dict, dtype_bytes: int = 2) -> int:
    """Logical KV bytes per token for MHA, GQA and MQA, all layers.

    Raise RepresentationError if the config retains some other state.
    """
    raise NotImplementedError("HINT: a formula that returns a number for every input is not a compiler.")


def kv_bytes(cfg: dict, dtype_bytes: int = 2) -> int:
    """Logical retained bytes per token, all layers, for any supported config."""
    raise NotImplementedError("HINT: dispatch on the representation first.")


def physical_kv_bytes(cfg: dict, tp: int, dtype_bytes: int = 2) -> int:
    """KV bytes per token summed over all `tp` ranks, before page rounding.

    Uniform attention follows the pinned Qwen2 rule of Lesson 24.2. Raise MappingError if
    the KV heads can be neither split evenly nor copied evenly, or if the query heads do
    not divide by tp. For MLA the README gives no TP rule: return the logical value at
    tp == 1 and raise MappingError otherwise.
    """
    raise NotImplementedError("HINT: how many KV heads does one rank hold? Then count ranks.")


def decode_flops(cfg: dict, context: int) -> int:
    """FLOPs for one decode token with `context` retained tokens. Uniform attention only."""
    raise NotImplementedError("HINT: one part does not depend on context, one part is linear in it.")


def kv_batch(cfg: dict, context: int, usable_bytes: int, weight_bytes: int | None = None) -> int:
    """Screening B_KV: whole requests of `context` tokens that fit beside the weights.

    Logical KV bytes, even sharding. weight_bytes overrides parameters * bytes_per_parameter
    (needed when a checkpoint mixes dtypes). Zero if the weights do not fit.
    """
    raise NotImplementedError("HINT: subtract first, then round down once.")


def resource_vector(cfg: dict, context: int, batch: int, flops_per_s: float, hbm_bytes_per_s: float) -> list[Entry]:
    """Labeled entries for one decode step of `batch` sequences at `context`. Uniform attention only.

    Names: parameters, weight_bytes, kv_bytes_per_token, state_bytes_per_request,
    decode_flops_per_token, step_hbm_bytes, step_flops, step_time_memory_s,
    step_time_compute_s, step_time_bound_s.
    """
    raise NotImplementedError("HINT: a value that used a bandwidth or FLOP/s ceiling is no longer logical.")
