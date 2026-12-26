import math

import pytest
from hypothesis import given, settings, strategies as st

from config import GB, Event, Model, Plan
from ledger import (layer_activation_bytes, largest_fitting_seq, peak_ledger, peak_snapshot, persistent_bytes,
                    replayed_flops, shard_elements, step_volume_bytes)
from memtrace import replay_pool, step_trace

HSTATE = "HINT: which of parameters (2), gradients (2) and optimizer state (12) is sharded at this stage?"
HPEAK = "HINT: at the worst moment, which copies are alive together?"
HSNAP = "HINT: the parts must describe one single moment, not the largest value each tag ever had."


def test_worked_example_26_1():
    got = [persistent_bytes(1e9, 8, s) / GB for s in ("ddp", "zero1", "zero2", "zero3")]
    assert got == pytest.approx([16, 5.5, 3.75, 2]), HSTATE
    assert step_volume_bytes(1e9, "zero1") == step_volume_bytes(1e9, "zero2") == 4 * GB, "HINT: elements, then bytes."
    assert step_volume_bytes(1e9, "zero3") == 6 * GB, "HINT: stage 3 also gathers parameters."


@given(st.sampled_from(["zero1", "zero2", "zero3"]))
def test_one_rank_is_the_same_as_ddp(strategy):
    assert persistent_bytes(7e9, 1, strategy) == persistent_bytes(7e9, 1, "ddp"), HSTATE


def test_padding_depends_on_the_layout():
    shapes = [(10, 3), (5,)]
    assert shard_elements(shapes, 4, "fsdp1") == 9, "HINT: 35 elements in one flat tensor, over 4 ranks."
    assert shard_elements(shapes, 4, "fsdp2") == 11, "HINT: rows are not split. Pad 10 rows, then pad 5 rows."
    assert shard_elements([(8, 3), (4,)], 4, "fsdp1") == shard_elements([(8, 3), (4,)], 4, "fsdp2") == 7, \
        "HINT: no padding is needed when everything divides."


def test_worked_example_26_2():
    a = (4096, 1, 4096, 32)
    assert layer_activation_bytes(*a, 1, "none") / 1e6 == pytest.approx(3254.8, abs=0.1), "HINT: 5as/h is 160 here."
    assert layer_activation_bytes(*a, 8, "none") / 1e6 == pytest.approx(406.8, abs=0.1), "HINT: TP+SP divides by t."
    assert layer_activation_bytes(*a, 8, "selective") / 1e6 == pytest.approx(71.3, abs=0.1), "HINT: 34sbh/t."
    assert layer_activation_bytes(*a, 1, "full") / 1e6 == pytest.approx(33.6, abs=0.1), "HINT: only a boundary stays."
    short = (128, 1, 4096, 32, 1)
    saved = 1 - layer_activation_bytes(*short, "selective") / layer_activation_bytes(*short, "none")
    assert saved == pytest.approx(5 / 39), "HINT: at s = 128 the score term is small."


def test_replay_cost():
    assert replayed_flops(100, 2, 10, "none") == 0, "HINT: nothing is replayed."
    # Q K^T is [s, h/a] x [h/a, s] for each head: 2 s s h/a, times a heads. Then scores x V.
    assert replayed_flops(100, 2, 10, "selective") == 800_000, "HINT: two products contain s twice. Count both."
    assert replayed_flops(100, 2, 10, "full") - replayed_flops(100, 2, 10, "selective") == 480_000, \
        "HINT: four h x h projections and an MLP with 4h, for every token."


def test_peak_terms_are_separate_and_complete():
    model = Model(layers=4, h=64, heads=4)
    base = dict(n=8, groups=(1, 2, 1), seq=128, workspace=1000.0)
    none = peak_ledger(model, Plan(policy="none", **base))
    assert set(none) == {"persistent", "activation", "recompute", "gather", "workspace"}, HPEAK
    one = layer_activation_bytes(128, 1, 64, 4, 1, "none")
    layer = sum(math.prod(s) for s in model.layer_shapes())
    assert none["activation"] == pytest.approx(4 * one) and none["recompute"] == 0, HPEAK
    assert none["gather"] == 2 * 2 * layer, "HINT: the largest group decides, and it holds 2-byte parameters."
    assert none["workspace"] == 1000, HPEAK
    assert peak_ledger(model, Plan(strategy="zero2", **base))["gather"] == 0, "HINT: what is already whole is not gathered."
    full, sel = (peak_ledger(model, Plan(policy=p, **base)) for p in ("full", "selective"))
    assert full["recompute"] == pytest.approx(one), "HINT: replay brings a whole layer back for a moment."
    assert sel["recompute"] == pytest.approx(5 * 4 * 128 ** 2), "HINT: only the score term comes back."


def test_in_flight_and_tp():
    model = Model(layers=2, h=64, heads=4)
    a = peak_ledger(model, Plan(groups=(1, 1), policy="full", seq=64))
    b = peak_ledger(model, Plan(groups=(1, 1), policy="full", seq=64, in_flight=3))
    c = peak_ledger(model, Plan(groups=(1, 1), policy="full", seq=64, tp=4))
    assert b["activation"] == pytest.approx(3 * a["activation"]), "HINT: Lesson 26.2, pipeline in-flight multiplicity."
    assert b["recompute"] == a["recompute"], "HINT: only one microbatch is in backward."
    assert c["activation"] == pytest.approx(a["activation"] / 4) and c["gather"] < a["gather"] / 3.9, \
        "HINT: tensor parallelism cuts activations and the parameters of this rank."


def test_snapshot_is_one_moment():
    ev = [Event("alloc", "a", "x", 5), Event("alloc", "b", "y", 3), Event("free", "a", "", 0),
          Event("alloc", "c", "y", 4), Event("alloc", "a", "z", 2), Event("free", "b", "", 0),
          Event("alloc", "d", "x", 1)]
    assert peak_snapshot(ev) == (9, {"y": 7, "z": 2}), HSNAP


@settings(max_examples=60, deadline=None)
@given(st.lists(st.tuples(st.integers(1, 9), st.sampled_from("xyz"), st.booleans()), min_size=1, max_size=25))
def test_snapshot_parts_sum_to_peak(items):
    ev = []
    for i, (size, tag, freed) in enumerate(items):
        ev.append(Event("alloc", str(i), tag, size))
        if freed:
            ev.append(Event("free", str(i), "", 0))
    peak, parts = peak_snapshot(ev)
    kept = [0]
    for size, _, freed in items:
        kept.append(kept[-1] + (0 if freed else size))
    assert peak == max(k + size for k, (size, _, _) in zip(kept, items)), HSNAP
    assert sum(parts.values()) == peak and all(parts.values()), HSNAP


def test_ledger_against_the_trace():
    """Without sharded gradients the ledger should be exact. With them the trace knows more."""
    model = Model(layers=4, h=256, heads=8)
    plan = dict(groups=(1, 1, 1, 1), n=8, seq=512, workspace=1e6)
    for policy in ("none", "selective", "full"):
        for strategy in ("ddp", "zero1"):
            p = Plan(strategy=strategy, policy=policy, in_flight=2, **plan)
            assert sum(peak_ledger(model, p).values()) == pytest.approx(peak_snapshot(step_trace(model, p))[0], rel=1e-3), \
                f"{strategy}, {policy}. {HPEAK}"
    p = Plan(policy="none", **plan)
    peak, parts = peak_snapshot(step_trace(model, p))
    assert parts["gradient"] == parts["gather"], HSNAP
    assert sum(peak_ledger(model, p).values()) == pytest.approx(peak - parts["gradient"], rel=1e-3), HPEAK


def test_boundary_search():
    calls = []

    def peak(s):
        calls.append(s)
        return s * 10.0

    assert largest_fitting_seq(peak, 10240.0) == 1024, "HINT: exactly at capacity still fits."
    assert largest_fitting_seq(peak, 10239.0) == 768 and largest_fitting_seq(peak, 1.0) == 0, "HINT: check the ends."
    assert largest_fitting_seq(peak, 1e12) == 131072, "HINT: the limit itself is allowed."
    assert max(calls) <= 131072 and len(calls) <= 80, "HINT: halve the range each time."


def test_pool_gives_up_only_when_live_memory_does_not_fit():
    ev = step_trace(Model(), Plan(policy="full"))
    peak = replay_pool(ev)
    assert peak >= peak_snapshot(ev)[0], "HINT: reserved memory cannot be below allocated memory."
    assert replay_pool(ev, 0.5 * peak_snapshot(ev)[0]) is None, HSNAP
