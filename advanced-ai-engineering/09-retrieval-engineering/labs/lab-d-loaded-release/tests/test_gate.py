"""Lab D: the gate asks for evidence, not for the absence of bad news."""
from gate import decide

LIM = {"min_gain": 0.0, "max_slice_loss": 0.05, "max_p99_ms": 200, "min_within_slo": 0.99}
UP = {"mean": 0.05, "lo": 0.02, "hi": 0.08, "n": 100}
LOAD = {"p99_ms": 150.0, "within_slo": 0.995}
H = "HINT: test the end of the interval that hurts, not the mean."


def test_clean_release():
    assert decide(UP, {"id": {"mean": 0, "lo": -0.05, "hi": 0.05, "n": 30}}, LOAD, LIM) \
        == {"decision": "release", "violations": []}, f"a possible loss of exactly 0.05 is allowed. {H}"


def test_uncertain_gain_and_slice_loss():
    noisy = {"mean": 0.05, "lo": 0.0, "hi": 0.1, "n": 9}
    assert decide(noisy, {}, LOAD, LIM)["violations"] == ["gain"], H
    small = {"mean": 0.01, "lo": -0.12, "hi": 0.14, "n": 4}
    got = decide(UP, {"rare": small, "id": UP, "a": small}, LOAD, LIM)
    assert got == {"decision": "hold", "violations": ["slice:a", "slice:rare"]}, \
        f"a mean of +0.01 on 4 queries does not rule out a loss of 0.12. {H}"


def test_load_limits_and_missing_evidence():
    bad = decide(UP, {}, {"p99_ms": float("inf"), "within_slo": 0.9}, LIM)
    assert bad["violations"] == ["p99", "within_slo"], "HINT: infinity is above every limit."
    none = {"mean": None, "lo": None, "hi": None, "n": 0}
    got = decide(none, {"x": none}, {"p99_ms": float("nan"), "within_slo": None}, LIM)
    assert got["violations"] == ["gain", "slice:x", "p99", "within_slo"], \
        "HINT: a check without a number has not passed. Remember how NaN compares."
