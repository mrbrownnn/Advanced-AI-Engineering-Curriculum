import hashlib

import pytest

import diagnose as d
import service

# Fingerprint of the set of supported hypotheses per case (not readable on purpose).
EXPECTED = {"case-1": "c4daf3d3c6cbed6f", "case-2": "e464d26d7ee96f22", "case-3": "740027358fb8e875",
            "case-4": "d99962994d8bfb28", "case-5": "f6eac18f458766d7", "case-6": "d66de4eaf7db8a91",
            "case-7": "65556712189b35d7", "case-8": "c27401b19200c47d"}


@pytest.mark.parametrize("name", list(EXPECTED))
@pytest.mark.parametrize("seed", [0, 11])
def test_case_diagnosis(fixture, name, seed):
    healthy_cfg = {**fixture["healthy"], "seed": seed}
    cfg = {**healthy_cfg, **fixture["cases"][name]}
    trials = {h: service.run(d.intervene(h, cfg)) for h in d.HYPOTHESES}
    out = d.diagnose(service.run(healthy_cfg), service.run(cfg), trials)
    assert set(out) == set(d.HYPOTHESES), "HINT: give a verdict for every hypothesis."
    supported = ",".join(sorted(k for k, v in out.items() if v == "supported"))
    got = hashlib.sha256(f"{name}:{supported}".encode()).hexdigest()[:16]
    assert got == EXPECTED[name], (f"HINT: {name} (you said [{supported}]). For each supported cause, is its own "
                                   "signal abnormal AND does its intervention remove the symptom?")


@pytest.mark.parametrize("hypothesis,key,value", [
    ("encoder_work", "half_patches", True), ("padding", "mixed_shapes", False),
    ("capacity", "kv_capacity", 120000), ("engine_allocation", "kv_block", 16),
    ("fragmentation", "aged_entries", 0), ("host", "cpu_workers", 16)])
def test_one_change_per_intervention(fixture, hypothesis, key, value):
    cfg = {**fixture["healthy"], "mixed_shapes": True, "kv_block": 4096, "aged_entries": 30}
    before = dict(cfg)
    out = d.intervene(hypothesis, cfg)
    assert cfg == before, "HINT: do not mutate the incident config."
    assert out[key] == value, f"HINT: what single change tests {hypothesis}?"
    assert {k for k in out if out[k] != cfg[k]} <= {key}, "HINT: change one thing at a time."


def snap(live, limit=1000, failing=None):
    return {"limit_mib": limit, "live": live, "failing_mib": failing, "reserved_mib": limit,
            "allocated_mib": sum(s for _, s in live)}


def test_free_ranges():
    assert d.largest_free_mib(snap([])) == 1000, "HINT: nothing allocated."
    assert d.largest_free_mib(snap([[600, 100], [100, 100]])) == 400, "HINT: blocks arrive unsorted or not."
    assert d.largest_free_mib(snap([[0, 100], [700, 100]])) == 600, "HINT: holes between blocks."
    assert d.largest_free_mib(snap([[500, 100]])) == 500, "HINT: before the first block too."


def test_fragmentation_needs_split_free_memory():
    split = [[200, 100], [500, 100], [800, 100]]
    assert d.is_fragmented(snap(split, failing=300)), "HINT: 700 free in total, no range holds 300."
    assert not d.is_fragmented(snap(split, failing=200)), "HINT: a range can hold it."
    assert not d.is_fragmented(snap(split, failing=900)), "HINT: it would not fit even if defragmented."
    assert not d.is_fragmented(snap(split)), "HINT: nothing failed."
    assert not d.is_fragmented(snap([[0, 10]], failing=50)), "HINT: a large cached gap is not evidence."


def test_no_trial_no_verdict(fixture):
    t = service.run(fixture["healthy"])
    out = d.diagnose(t, t, {})
    assert set(out.values()) == {"untested"}, "HINT: an untested hypothesis is neither supported nor rejected."


def test_healthy_run_supports_nothing(fixture):
    cfg = fixture["healthy"]
    t = service.run(cfg)
    trials = {h: service.run(d.intervene(h, cfg)) for h in d.HYPOTHESES}
    assert "supported" not in d.diagnose(t, t, trials).values(), "HINT: no symptom, no cause."
