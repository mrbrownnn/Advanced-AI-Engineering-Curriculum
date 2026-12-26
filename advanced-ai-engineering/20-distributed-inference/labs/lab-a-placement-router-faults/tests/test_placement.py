import pytest

from placement import (GIB, Model, capacity_lost_per_fault, expected_availability, g_min, kv_bytes_per_token,
                       max_resident_tokens, payload_per_gpu_gib, smallest_tp, straggler_loss, weight_bytes)

M70 = Model(70e9, 80, 64, 8, 128)
M32 = Model(32e9, 48, 64, 8, 128)


def test_payload_worked_example():
    assert weight_bytes(M70) == 140e9, "HINT: bf16 is 2 bytes per parameter. Return bytes, not GB."
    assert kv_bytes_per_token(M70) == 327_680, "HINT: keys and values, every layer, KV heads only."
    assert kv_bytes_per_token(M32) == 196_608, "HINT: does your formula use the query heads?"
    assert payload_per_gpu_gib(M70, 400_000, 4) == pytest.approx(63.11, abs=0.01), "HINT: GB and GiB differ by 7%."
    assert payload_per_gpu_gib(M70, 400_000, 8) == pytest.approx(31.56, abs=0.01), "HINT: GB and GiB differ by 7%."


def test_kv_element_size_is_separate_from_weight_size():
    m = Model(70e9, 80, 64, 8, 128, bytes_per_param=0.5, bytes_per_kv=1)
    assert (weight_bytes(m), kv_bytes_per_token(m)) == (35e9, 163_840), \
        "HINT: quantized weights do not change the KV element size."


def test_g_min_and_legal_tp():
    assert g_min(M70, 400_000, 76.0) == 4, "HINT: Lesson 20.1 gets 3.32 before rounding."
    assert g_min(M32, 200_000, 48.0) == 3, "HINT: 96.23 / 48 is just above 2."
    assert smallest_tp(M32, 200_000, 48.0) == 4, "HINT: can 8 KV heads be split over 3 ranks?"
    assert smallest_tp(M70, 400_000, 76.0) == 4
    assert smallest_tp(M70, 400_000, 76.0, headroom_gib=13.0) == 8, \
        "HINT: TP4 leaves only 12.89 GiB per GPU. Is headroom part of your check?"
    with pytest.raises(ValueError):
        smallest_tp(M70, 5_000_000, 76.0)


def test_smallest_tp_checks_query_heads_too():
    odd = Model(32e9, 48, 60, 8, 128)
    with pytest.raises(ValueError):
        smallest_tp(odd, 1_000_000, 48.0)   # TP8 would fit, but 60 query heads do not split by 8


def test_resident_tokens_of_plan_b():
    headroom = 76.0 - payload_per_gpu_gib(M70, 400_000, 4)
    got = max_resident_tokens(M70, 8, 76.0, headroom)
    assert got == pytest.approx(1.227e6, rel=0.003), "HINT: headroom is per GPU; weights are per group."
    assert max_resident_tokens(M70, 4, 76.0, headroom) == pytest.approx(400_000, abs=1)
    assert max_resident_tokens(M70, 1, 76.0, 0) == 0, "HINT: the weights alone do not fit. Tokens cannot be negative."
    assert isinstance(got, int) and got * 327_680 + 140e9 <= 8 * (76.0 - headroom) * GIB


@pytest.mark.parametrize("replicas,g,lost,avail,slow", [
    (16, 4, 0.0625, 0.961, 0.0104), (8, 8, 0.125, 0.923, 0.0208), (2, 32, 0.5, 0.725, 0.0833)])
def test_failure_domains(replicas, g, lost, avail, slow):
    assert capacity_lost_per_fault(replicas) == pytest.approx(lost), "HINT: the failure domain is the group."
    assert expected_availability(0.01, g) == pytest.approx(avail, abs=5e-4), "HINT: all g GPUs must be up."
    assert straggler_loss(1.2, replicas) == pytest.approx(slow, abs=5e-5), \
        "HINT: at 1.2x step time the group still makes 1/1.2 of its tokens."
