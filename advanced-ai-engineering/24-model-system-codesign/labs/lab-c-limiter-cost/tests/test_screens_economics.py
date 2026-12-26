"""README tables for ceilings, cost, thresholds and dominance."""
from dataclasses import replace

import pytest

from economics import cost_per_million, dominates, goodput_needed, replicas, switching_point
from screens import ceilings, limiter, pressures
from world import GQA, MHA, MOE

GQA12 = replace(GQA, hbm_bytes_per_s=12e12)


@pytest.mark.parametrize("c,kv,bandwidth,binds", [(MHA, 19, 37, "kv"), (GQA, 163, 303, "scheduler"), (GQA12, 163, 124, "bandwidth")],
                         ids=["mha", "gqa 24 TB/s", "gqa 12 TB/s"])
def test_lesson_24_3_table(c, kv, bandwidth, binds):
    b = ceilings(c, 8192, 0.040, 128)
    assert b["kv"] == kv, "HINT: the pool is what remains after the weights."
    assert b["bandwidth"] == bandwidth, "HINT: weights are read once per step, whatever the batch."
    assert b["scheduler"] == 128 and limiter(b) == binds, "HINT: the smallest ceiling binds first."
    assert "network" not in b, "HINT: this candidate has no all-to-all."


def test_compute_and_moe_ceilings():
    assert ceilings(GQA, 8192, 0.040, 128)["compute"] == 1557, "HINT: context adds FLOPs per token."
    b = ceilings(MOE, 8192, 0.040, 1024)
    assert b["kv"] == 833, "HINT: use the candidate's own state size."
    # 6,193,152 bytes per layer at 32 tokens per GPU, 58 layers, Gamma 1.3, 60 GB/s: 7.78 ms for a batch of 512.
    assert b["network"] == pytest.approx(512 * 40 / 7.783, abs=2), "HINT: a GPU carries batch / gpus tokens; Gamma stretches."


def test_impossible_budget_gives_zero():
    b = ceilings(GQA, 8192, 0.001, 128)
    assert b["bandwidth"] == 0, "HINT: 24 GB of budget cannot even read the weights."


def test_pressure_reaches_one_at_the_ceiling():
    for c in (MHA, GQA, GQA12, MOE):
        b = ceilings(c, 8192, 0.040, 128)
        for r, ceiling in b.items():
            assert pressures(c, ceiling, 8192, 0.040, 128)[r] <= 1 < pressures(c, ceiling + 1, 8192, 0.040, 128)[r], \
                f"{c.name}/{r}. HINT: ceiling and pressure are two views of one inequality."
    p = pressures(GQA, 0, 8192, 0.040, 128)
    assert p["kv"] == 0 and p["bandwidth"] == pytest.approx(0.1515, rel=1e-3), "HINT: an empty batch still reads weights."


def test_lesson_24_5_costs():
    assert [replicas(40, g) for g in (1.9, 2.1, 5.6, 6.0)] == [22, 20, 8, 7], "HINT: round up."
    assert replicas(40, 4.0) == 10, "HINT: an exact fit needs no spare replica."
    assert cost_per_million(40, 1.9, 24) == pytest.approx(3666.67, abs=0.01), "HINT: pay for whole replicas."
    assert cost_per_million(40, 5.6, 24) == pytest.approx(1333.33, abs=0.01), "HINT: divide by what you serve, not by capacity."
    assert cost_per_million(30, 1.4, 24) == pytest.approx(4888.89, abs=0.01)
    with pytest.raises(ValueError):
        print("HINT: zero goodput has no price", replicas(40, 0.0))


def test_lesson_24_6_threshold():
    need = goodput_needed(5.6, 24, 48)
    assert need == pytest.approx(11.2), "HINT: twice the price needs twice the goodput."
    xs, line = [50, 75, 100], [4.5 + 0.09 * x for x in (50, 75, 100)]
    assert switching_point(xs, line, need) == pytest.approx(74.44, abs=0.01), "HINT: interpolate between neighbours."
    assert switching_point(xs, line, 13.44) == pytest.approx(99.33, abs=0.01)
    assert switching_point(xs, line, 8.96) == 50, "HINT: already cheaper at the first measured point."
    assert switching_point(xs, line, 14.0) is None, "HINT: do not extend the line past the data."
    assert switching_point([1, 2, 3], [1.0, 5.0, 2.0], 3.0) == pytest.approx(1.5), "HINT: the first crossing counts."


def test_dominance():
    margins = {"cost": 100, "tail": 1}
    a, b = {"passes": True, "cost": 1000, "tail": 20}, {"passes": True, "cost": 1200, "tail": 20}
    assert dominates(a, b, margins) and not dominates(b, a, margins), "HINT: equal on one objective is no worse."
    assert not dominates({**a, "tail": 20.5}, b, margins), "HINT: slightly worse on one objective ends the claim."
    assert not dominates(a, {**b, "cost": 1050}, margins), "HINT: is the gain large enough to matter?"
    assert not dominates({**a, "passes": False}, b, margins), "HINT: the gate comes first."
