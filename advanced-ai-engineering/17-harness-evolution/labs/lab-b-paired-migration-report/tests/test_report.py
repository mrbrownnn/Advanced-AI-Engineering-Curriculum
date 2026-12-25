import json
import pathlib
import random

import pytest

import blocks
import data
import release

FIX = json.loads((pathlib.Path(__file__).parents[1] / "fixtures" / "lesson172.json").read_text())


def test_lesson_global_record():
    s = release.table_stats(**FIX["global"])
    assert s["n"] == 2000 and s["delta"] == pytest.approx(0.005) and s["r_reg"] == pytest.approx(0.06)
    assert s["sd"] == pytest.approx(0.3536, abs=1e-4), "HINT: d_i squared is 1 only on discordant items."
    rows = data.expand_counts(**FIX["global"])
    mean, lo, hi = blocks.mean_interval(blocks.block_effects(rows))
    assert (lo, hi) == pytest.approx((-0.0105, 0.0205), abs=2e-4), "HINT: paired t interval, ddof=1."
    assert release.gate_state(lo, hi, FIX["tau_global"]) == "undetermined"
    assert release.flip_table(rows) == FIX["global"]


def test_lesson_slice_and_hold():
    rows = data.expand_counts(**FIX["global"], slice_name="other")
    rows += data.expand_counts(**FIX["structured_refund"], slice_name="structured_refund")
    contract = {"block": "item_id", "tau_global": 1.0, "confidence": 0.95,
                "tau_slices": {"structured_refund": FIX["tau_slice"]}}
    rep = release.release_report(rows, contract)
    g = rep["gates"]["structured_refund"]
    assert (g["lower"], g["upper"]) == pytest.approx((-0.3249, -0.2084), abs=3e-4)
    assert g["state"] == "refuted" and rep["gates"]["global"]["n_blocks"] == 2300
    assert rep["decision"] == "HOLD", "HINT: can a good global gate buy back a refuted slice?"


def test_gate_states_and_decisions():
    assert release.gate_state(-0.01, 0.02, 0.01) == "pass", "HINT: the boundary L = -tau passes."
    assert release.gate_state(-0.05, -0.01, 0.01) == "undetermined"
    assert release.gate_state(-0.05, -0.011, 0.01) == "refuted"
    assert release.decide(["pass", "pass"]) == "RELEASE"
    assert release.decide(["pass", "undetermined"]) == "INCONCLUSIVE", \
        "HINT: absence of refutation is not a pass."
    assert release.decide(["undetermined", "refuted"]) == "HOLD"
    assert release.decide([]) == "INCONCLUSIVE"


def test_absent_critical_slice_cannot_release():
    rows = data.expand_counts(400, 0, 0, 0, "faq")
    contract = {"block": "item_id", "tau_global": 0.01, "confidence": 0.95,
                "tau_slices": {"structured_refund": 0.02}}
    rep = release.release_report(rows, contract)
    assert rep["decision"] == "INCONCLUSIVE", "HINT: what did you measure on the missing slice?"


def test_repeats_are_not_new_items():
    base = data.expand_counts(40, 6, 10, 4)
    tripled = [{**r, "repeat": k} for k in range(3) for r in base]
    a = blocks.mean_interval(blocks.block_effects(base))
    b = blocks.mean_interval(blocks.block_effects(tripled))
    assert b == pytest.approx(a), "HINT: copying a generation adds no independent information."


def test_block_effects_ignore_order_and_weight_the_whole_block():
    rows = data.generate(3, n_users=40, repeats=3)
    shuffled = rows[:]
    random.Random(0).shuffle(shuffled)
    assert blocks.block_effects(shuffled, "user_id") == pytest.approx(
        blocks.block_effects(rows, "user_id")), "HINT: identity comes from keys, not position."
    assert len(blocks.block_effects(rows, "user_id")) == 40
    assert len(blocks.block_effects(rows, "item_id")) == 160


def test_broken_pairs_are_refused():
    rows = data.expand_counts(3, 1, 1, 1)
    with pytest.raises(ValueError):
        blocks.paired_rows(rows[:-1])
    with pytest.raises(ValueError):
        blocks.paired_rows(rows + rows[:1])


def test_unpaired_is_wider_on_paired_data():
    rows = data.expand_counts(**FIX["global"])
    _, lo, hi = blocks.mean_interval(blocks.block_effects(rows))
    diff, ulo, uhi = blocks.unpaired_interval(rows)
    assert diff == pytest.approx(0.005)
    assert uhi - ulo > 1.05 * (hi - lo), "HINT: pairing removes item-to-item difficulty."


def test_flip_table_majority_and_tie():
    def rows(item, old, new):
        return [{"item_id": item, "arm": a, "passed": p, "repeat": i}
                for a, v in (("old", old), ("new", new)) for i, p in enumerate(v)]
    t = release.flip_table(rows("x", [1, 1, 0], [1, 0, 0]) + rows("y", [1, 0], [1, 1]))
    assert t == {"a": 0, "b": 1, "c": 1, "d": 0}, "HINT: a tie does not pass."


def test_planning_size():
    assert release.required_blocks(0.005, 0.3536, 0.01) in (4362, 4363), "HINT: Lesson 17.2, round up."
    assert release.required_blocks(0.0, 0.3536, 0.01) > 9000
    with pytest.raises(ValueError):
        release.required_blocks(-0.01, 0.3, 0.01)
