"""Page arithmetic along the pinned path, with the README's numbers as oracles."""
import pytest

from pages import (PageSpec, achieved_concurrency, block_bytes, latent_spec, local_kv_heads, max_concurrency, num_blocks,
                   page_bytes, reconcile, uniform_spec)
from world import GIB, MODELS

Q72, Q7, DS = MODELS["qwen2.5-72b"], MODELS["qwen2.5-7b"], MODELS["deepseek-v3"]


def test_local_heads():
    assert [local_kv_heads(8, t) for t in (1, 2, 8, 16, 32)] == [8, 4, 1, 1, 1], "HINT: split, then copy."
    for total, tp in ((8, 3), (8, 12), (12, 8)):
        with pytest.raises(ValueError):
            print("HINT: some rank would hold a different number of heads", local_kv_heads(total, tp))


@pytest.mark.parametrize("tp,group_bytes", [(1, 327_680), (8, 327_680), (16, 655_360)])
def test_bytes_per_token_over_the_group(tp, group_bytes):
    spec = uniform_spec(Q72, tp, 16)
    assert block_bytes(spec, 80) * tp // 16 == group_bytes, "HINT: above 8 ranks each rank keeps a full KV head."


def test_page_scales_with_block_size_and_dtype():
    assert page_bytes(uniform_spec(Q72, 8, 16)) == 8192, "HINT: one head, 16 states, K and V, two bytes."
    assert page_bytes(uniform_spec(Q72, 8, 64)) == 4 * 8192
    assert page_bytes(uniform_spec(Q72, 8, 16, dtype_bytes=1)) == 4096


def test_latent_spec():
    spec = latent_spec(DS, 16)
    assert (spec.num_kv_heads, spec.head_size, spec.head_size_v) == (1, 576, 0), "HINT: one latent plus the RoPE key; no V."
    assert block_bytes(spec, 61) == 16 * 70_272
    for wrong in (lambda: uniform_spec(DS, 16, 16), lambda: latent_spec(Q72, 16)):
        with pytest.raises(ValueError):
            print("HINT: each spec class describes one kind of state", wrong())


def test_alignment_rounds_the_page():
    assert page_bytes(latent_spec(DS, 16, alignment=4096)) == 20_480, "HINT: 18,432 bytes do not fill five units of 4,096."
    assert page_bytes(PageSpec(1, 128, 128, 2, 16, alignment=4096)) == 8192, "HINT: an aligned page needs no padding."


def test_capacity_number():
    blocks = num_blocks(68 * GIB - Q72["weight_bytes"] // 8, block_bytes(uniform_spec(Q72, 8, 16), 80))
    assert int(max_concurrency(blocks, 16, 8192)) == 163, "HINT: Lesson 24.2 capacity screen, seen from one rank."
    assert num_blocks(1000, 300) == 3 and num_blocks(-5, 300) == 0
    assert max_concurrency(100, 16, 17) == 50, "HINT: whole blocks per request."
    assert max_concurrency(100, 16, 48) == pytest.approx(33.33, abs=0.01), "HINT: do not round the result."


def test_achieved_concurrency():
    assert achieved_concurrency(10, 16, [16, 17, 100, 16]) == 3, "HINT: 1 + 2 + 7 blocks fill the pool."
    assert achieved_concurrency(9, 16, [16, 17, 100, 16]) == 2, "HINT: the queue is first come, first served."
    assert achieved_concurrency(100, 16, [16, 16]) == 2


def test_reconcile_separates_memory_from_model():
    assert reconcile(1000, 900, 10, 90) == {"predicted": 100, "memory": 10, "unexplained": 0}, \
        "HINT: less memory than planned is explained once you use the measured value."
    r = reconcile(1000, 900, 10, 75)
    assert (r["memory"], r["unexplained"]) == (10, 15), "HINT: the rest says that the page size is wrong."
    assert reconcile(1000, 1000, 10, 200)["unexplained"] == -100, "HINT: keep the sign."
