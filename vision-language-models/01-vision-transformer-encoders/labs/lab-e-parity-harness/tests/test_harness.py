import pathlib
import sys

import pytest
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "fixtures"))
from harness import (FEATURES, STAGES, compare, compare_stages, first_divergent_stage, first_failure, gate,  # noqa: E402
                     missing_features, ulp)
from scenes import upload_set  # noqa: E402
from tiny_vit import load  # noqa: E402

BF16, FP32 = torch.bfloat16, torch.float32


@pytest.mark.parametrize("dtype", [BF16, FP32])
def test_ulp_is_the_distance_to_the_next_value(dtype):
    x = torch.tensor([1.0, 1.5, 2.0, -3.0, 0.1, 474.0], dtype=dtype)
    view = torch.int16 if dtype == BF16 else torch.int32
    away = (x.view(view) + 1).view(dtype)                 # the next representable value away from zero
    want = (away.double() - x.double()).abs()
    assert torch.equal(ulp(x, dtype), want), "HINT: the step doubles at every power of two. The sign does not matter."
    assert float(ulp(torch.zeros(1, dtype=dtype), dtype)) > 0, "HINT: 0 has a step too. Do not divide by zero."


def test_compare_casts_before_it_subtracts():
    gold = torch.tensor([1.0, 1.0, 1.0, 1.0])
    cand = torch.tensor([1.0, 1.001, 1.0078125, 1.0])     # 1.001 rounds to 1.0 in BF16; the next is one step
    got = compare(cand, gold, BF16)
    assert got == {"delta_max": 0.0078125, "rho": 0.25, "steps_max": 1.0}, "HINT: what does the encoder see in BF16?"
    assert compare(cand, gold, FP32)["rho"] == 0.5, "HINT: in FP32 both changes are visible."


def test_steps_are_relative_to_the_gold_value():
    got = compare(torch.tensor([129.0, 0.5]), torch.tensor([128.0, 0.5]), BF16)
    assert got["delta_max"] == 1.0 and got["steps_max"] == 1.0, "HINT: at 128 one BF16 step is 1.0."


def test_compare_images_in_levels():
    a, b = torch.tensor([10, 0], dtype=torch.uint8), torch.tensor([12, 0], dtype=torch.uint8)
    for x, y in ((a, b), (b, a)):
        assert compare(x, y) == {"delta_max": 2.0, "rho": 0.5, "steps_max": 2.0}, "HINT: uint8 differences wrap around."


def test_shape_mismatch_is_a_total_failure():
    got = compare(torch.zeros(3, 4), torch.zeros(4, 3), BF16)
    assert got == {"delta_max": float("inf"), "rho": 1.0, "steps_max": float("inf")}, "HINT: do not let it broadcast or raise."


def fake(**changed):
    return {s: changed.get(s, {"delta_max": 0.0, "rho": 0.0, "steps_max": 0.0}) for s in STAGES}


BAD = {"delta_max": 9.0, "rho": 0.9, "steps_max": 50.0}
ROUNDING = {"delta_max": 0.0078, "rho": 0.004, "steps_max": 1.0}


def test_first_divergent_stage():
    assert first_divergent_stage(fake()) is None, "HINT: identical runs have no divergent stage."
    assert first_divergent_stage(fake(tokens=BAD, normalized=ROUNDING, pooled=BAD)) == "normalized", \
        "HINT: pipeline order, not size of the difference."


def test_first_failure_respects_limits():
    limits = {"normalized": (1, 0.004), "tokens": (4, 1)}
    assert first_failure(fake(normalized=ROUNDING, pooled=BAD), limits) is None, "HINT: equal to the limit passes; pooled has no limit."
    assert first_failure(fake(normalized={**ROUNDING, "rho": 0.5}, tokens=BAD), limits) == "normalized", "HINT: rho alone can fail."
    assert first_failure(fake(normalized={**ROUNDING, "steps_max": 2.0}), limits) == "normalized", "HINT: steps alone can fail."


def test_gate_judges_every_image():
    limits = {"normalized": (1, 0.01)}
    good = {"diffs": fake(), "cosine": 1.0}
    reports = {f"ok-{i}": good for i in range(99)}
    assert gate(reports, limits, 0.999) == [], "HINT: nothing differs, so nothing fails."
    reports["turned"] = {"diffs": fake(normalized=BAD), "cosine": 0.2}
    reports["drift"] = {"diffs": fake(pooled=BAD), "cosine": 0.99}
    reports["broken"] = {"diffs": fake(), "cosine": float("nan")}
    assert gate(reports, limits, 0.999) == [("turned", "normalized"), ("drift", "cosine"), ("broken", "cosine")], \
        "HINT: 3 bad images among 102 must all be named. NaN is not a pass."


def test_missing_features():
    full = upload_set(0, 1)
    assert missing_features(full) == [], "HINT: the shipped set has every feature."
    assert missing_features([u for u in full if u.kind == "photo"]) == ["exif", "alpha", "trns", "gray"], "HINT: keep the order of FEATURES."
    assert missing_features([]) == list(FEATURES), "HINT: an empty set covers nothing."
    assert missing_features([u for u in full if not u.name.startswith("odd")]) == ["odd size"], "HINT: 113 x 171 is the odd one."


@pytest.mark.parametrize("fault", ["none", "EXIF ignored", "crop shifted 1 px", "normalized twice", "transposed positions"])
def test_harness_names_the_stage_of_an_injected_fault(fault):
    """Needs `load_rgb` and `normalize` from Lab A."""
    from pipelines import FAULTS, run
    model = load("toy-clip")
    ups = [u for u in upload_set(3, 1) if u.kind == "EXIF photo"]
    diffs = compare_stages(run(ups, model, FP32, fault)[0], run(ups, model, FP32)[0], FP32)
    assert first_divergent_stage(diffs) == FAULTS[fault], f"HINT: {fault}: print rho for every stage."
