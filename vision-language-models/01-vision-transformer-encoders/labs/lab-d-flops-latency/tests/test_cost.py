import pathlib
import sys

import pytest
import torch
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "fixtures"))
from cost import (attention_share, block_flops, crossover, encoder_flops, find_mixed_conditions, summarize,  # noqa: E402
                  time_exponents, time_runs)
from encoders import DEPTH, DIM, HEADS, Block, backend, build, image  # noqa: E402


@pytest.mark.parametrize("n,lin,att,total", [(576, 14.50, 1.36, 380.5), (2304, 57.98, 21.74, 1913.4), (9216, 231.93, 347.89, 13915.7)])
def test_lesson_table(n, lin, att, total):
    got = block_flops(n, 1024)
    assert (got[0] / 1e9, got[1] / 1e9) == pytest.approx((lin, att), abs=6e-3), "HINT: ViT-L row of Lesson 1.6."
    assert encoder_flops(n, 1024, 24) / 1e9 == pytest.approx(total, abs=0.06), "HINT: 24 blocks."


def test_formula_matches_a_flop_counter():
    """PyTorch counts the matrix products of a real block. Attention is written out by hand here."""
    n = 50
    z = torch.zeros(1, n, DIM)
    block = Block()
    with FlopCounterMode(display=False) as linear, torch.no_grad():
        block.out(block.qkv(z)[..., :DIM])
        block.down(block.up(z))
    q = torch.zeros(HEADS, n, DIM // HEADS)
    with FlopCounterMode(display=False) as attention:
        (q @ q.transpose(1, 2)) @ q
    assert block_flops(n, DIM) == (linear.get_total_flops(), attention.get_total_flops()), \
        "HINT: count Q, K, V, the output projection and both MLP matrices. Two FLOPs per multiply-add. Heads cancel."


def test_prefix_tokens_count():
    assert encoder_flops(196, 768, 12, prefix=5) == encoder_flops(201, 768, 12), "HINT: 1 CLS + 4 registers are 5 more tokens."
    assert encoder_flops(196, 768, 12) / 1e9 == pytest.approx(34.7, abs=0.05), "HINT: ViT-B/16 at 224."


def test_share_and_crossover():
    n, side = crossover(768, 16)
    assert n == 4608 and side == pytest.approx(1086.1, abs=0.1), "HINT: about 68 patches of 16 px per side."
    assert attention_share(4608, 768) == 0.5, "HINT: at the crossover both parts are equal, so the share is one half."
    assert attention_share(576, 1024) == pytest.approx(0.0857, abs=1e-4), "HINT: 0.094 is attention over LINEAR."


def test_time_runs_uses_the_clock_correctly():
    log, now = [], [0.0]

    def clock():
        log.append("clock")
        return now[0]

    def fn():
        log.append("run")
        now[0] += 100.0 if log.count("run") <= 2 else 2.0      # two slow cold calls
    got = time_runs(fn, repeats=4, warmup=2, clock=clock)
    assert got == [2.0] * 4, f"HINT: got {got}. The cold calls must not be recorded."
    assert log == ["run"] * 2 + ["clock", "run", "clock"] * 4, "HINT: read the clock only around each recorded call."


def test_summary_resists_one_outlier():
    assert summarize([1, 2, 3, 4, 5]) == {"median": 3.0, "iqr": 2.0}, "HINT: 25th, 50th and 75th percentile."
    assert summarize([1, 2, 3, 4, 500]) == {"median": 3.0, "iqr": 2.0}, "HINT: a mean would move here."


def test_time_exponents():
    assert time_exponents([1, 10, 100], [1, 10, 1000]) == pytest.approx([1, 2]), "HINT: one slope per step, not one fit."
    assert time_exponents([1, 4, 16], [5, 5, 10]) == pytest.approx([0, 0.5]), "HINT: constant time has slope 0."


def test_mixed_conditions():
    a = {"backend": "math", "dtype": "fp32", "batch": 1, "threads": 1, "n": 16}
    assert find_mixed_conditions([a, {**a, "n": 64}]) == [], "HINT: n is the variable under test, not a condition."
    assert find_mixed_conditions([a, {**a, "dtype": "bf16", "backend": "fused"}]) == ["backend", "dtype"], "HINT: keep the order of keys."


def test_provided_encoders_give_equal_token_counts():
    for name in ("plain", "hierarchical"):
        with backend("math"):
            assert build(name)(image(4)).shape == (1, 16, DIM), "HINT: fixtures/encoders.py was changed."
    assert encoder_flops(16, DIM, DEPTH) == DEPTH * sum(block_flops(16, DIM)), "HINT: depth multiplies the block."
