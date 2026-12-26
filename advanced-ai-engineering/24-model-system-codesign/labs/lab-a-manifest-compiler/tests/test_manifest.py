"""Exact counts from the README, and refusals where a formula does not apply."""
import copy

import pytest

from manifest import (VALUE_CLASSES, MappingError, RepresentationError, decode_flops, is_mla, kv_batch, kv_bytes,
                      matmul_parameters, mha_counterfactual, parameter_table, physical_kv_bytes, resource_vector,
                      uniform_kv_bytes)
from world import FLOPS_PER_S, GIB, HBM_BYTES_PER_S, load

Q72, Q7, DS = load("qwen2.5-72b"), load("qwen2.5-7b"), load("deepseek-v3")
POOL = 8 * 68 * GIB


@pytest.mark.parametrize("cfg", [Q72, Q7], ids=["72b", "7b"])
def test_published_totals_are_exact(cfg):
    gap = sum(parameter_table(cfg).values()) - cfg["_published_parameters"]
    assert gap == 0, f"off by {gap:,}. HINT: compare the gap with V*d, with the q/k/v biases, and with the norms."


def test_terms_of_the_72b_table():
    t = parameter_table(Q72)
    assert t["attention"] == 80 * 150_994_944, "HINT: K and V project to the KV heads only."
    assert t["qkv_bias"] == 80 * 10_240 and t["norms"] == 80 * 16_384 + 8_192, "HINT: one bias per output; one final norm."
    assert parameter_table({**Q72, "tie_word_embeddings": True})["lm_head"] == 0, "HINT: a tied tensor is stored once."


def test_deepseek_table():
    t = parameter_table(DS)
    assert t["routed_experts"] == 653_908_770_816, "HINT: count the MoE layers, not all layers."
    assert t["routed_experts"] == 256 * t["shared_experts"], "HINT: the shared expert has the size of one routed expert."
    assert round(sum(t.values()) / 1e9) == 671, \
        f"{sum(t.values()):,}. HINT: recount attention with the widths in the docstring."


def test_matmul_parameters_and_flops():
    assert matmul_parameters(Q72) == 71_458_357_248, "HINT: the input embedding is a lookup, the LM head is a product."
    tied = {**Q72, "tie_word_embeddings": True}
    assert matmul_parameters(tied) == 71_458_357_248, "HINT: tying changes storage, not the work of the LM head."
    assert decode_flops(Q72, 8192) == 164_391_550_976, "HINT: attention adds 4*d*S per layer."
    assert decode_flops(Q72, 2048) - decode_flops(Q72, 0) == 4 * 8192 * 2048 * 80, "HINT: linear in the context."


def test_mha_counterfactual_changes_weights_too():
    before = copy.deepcopy(Q72)
    mha = mha_counterfactual(Q72)
    assert Q72 == before, "HINT: copy, do not mutate."
    assert "_published_parameters" not in mha, "HINT: nobody published this model."
    assert sum(parameter_table(mha).values()) == 82_102_591_488, "HINT: the K/V projections and biases widen."
    assert uniform_kv_bytes(mha) == 8 * uniform_kv_bytes(Q72) == 2_621_440, "HINT: K and V, every layer, every KV head."


def test_logical_state():
    assert kv_bytes(Q72) == 327_680 and kv_bytes(Q7) == 57_344, "HINT: K and V, every layer, every KV head."
    assert is_mla(DS) and not is_mla(Q72) and not is_mla(mha_counterfactual(Q72)), "HINT: look at the fields."
    assert kv_bytes(DS) == 70_272, "HINT: one latent plus one RoPE key per layer. There is no separate V."
    assert kv_bytes(DS, dtype_bytes=1) * 2 == kv_bytes(DS), "HINT: the dtype is an input."


def test_uniform_path_refuses_mla():
    for cfg in (DS, {k: v for k, v in DS.items() if k != "_source"}):
        with pytest.raises(RepresentationError):
            print("HINT: this config has num_key_value_heads, and the number means something else here:",
                  uniform_kv_bytes(cfg))


def test_tp_rule():
    assert [physical_kv_bytes(Q72, t) for t in (1, 4, 8)] == [327_680] * 3, "HINT: splitting heads adds nothing."
    assert physical_kv_bytes(Q72, 16) == 655_360, "HINT: a rank cannot hold half a KV head."
    assert physical_kv_bytes(mha_counterfactual(Q72), 16) == 2_621_440, "HINT: 64 KV heads split over 16 ranks."
    assert physical_kv_bytes(Q7, 4) == 57_344
    assert physical_kv_bytes(DS, 1) == 70_272


@pytest.mark.parametrize("cfg,tp", [(Q7, 8), (DS, 8), ({**Q72, "num_key_value_heads": 12}, 8),
                                    ({**Q72, "num_key_value_heads": 3}, 8)],
                         ids=["28 query heads over 8", "MLA latent", "12 KV heads over 8", "3 KV heads over 8"])
def test_impossible_or_unknown_mappings_raise(cfg, tp):
    with pytest.raises(MappingError):
        print("HINT: no rank layout exists, or the README gives no rule. Got", physical_kv_bytes(cfg, tp))


def test_capacity_screen():
    mha = mha_counterfactual(Q72)
    assert (kv_batch(Q72, 8192, POOL), kv_batch(mha, 8192, POOL)) == (163, 19), \
        "HINT: the pool is what remains after THIS model's weights, in bytes, not in GB."
    assert kv_batch(DS, 8192, 16 * 68 * GIB, DS["_stored_bytes"]) == 833, "HINT: use the stored bytes you were given."
    assert kv_batch(Q72, 8192, 100 * GIB) == 0, "HINT: never a negative batch."


def test_resource_vector_values_and_labels():
    v = {e.name: e for e in resource_vector(Q72, 8192, 32, FLOPS_PER_S, HBM_BYTES_PER_S)}
    assert v["step_hbm_bytes"].value == 231_311_753_216, "HINT: weights once per step, KV once per sequence."
    assert v["step_flops"].value == 5_260_529_631_232, "HINT: every sequence decodes one token."
    assert v["step_time_memory_s"].value == pytest.approx(9.638e-3, rel=1e-3)
    assert v["step_time_bound_s"].value == max(v["step_time_memory_s"].value, v["step_time_compute_s"].value), \
        "HINT: the step cannot beat the slower of the two."
    assert all(e.value_class in VALUE_CLASSES and e.unit and e.boundary for e in v.values()), "HINT: label everything."
    assert v["parameters"].value_class == "logical", "HINT: it follows from the manifest alone."
    assert {v[n].value_class for n in v if n.startswith("step_time")} == {"analytical bound"}, \
        "HINT: nobody measured this step, and it depends on an assumed ceiling."
    with pytest.raises(RepresentationError):
        print("HINT: the vector must not be weaker than the function it uses.",
              resource_vector({**DS, "bytes_per_parameter": 1}, 8192, 32, FLOPS_PER_S, HBM_BYTES_PER_S))
