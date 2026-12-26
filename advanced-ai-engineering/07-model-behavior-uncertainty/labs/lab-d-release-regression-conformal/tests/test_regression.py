import math
import pathlib
import sys

import pytest

import regression as rg

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "fixtures"))
import make_releases  # noqa: E402


def test_paired_delta_by_hand():
    r = rg.paired_delta([1, 1, 1, 0, 0, 1, 1, 1, 0, 1], [1, 0, 0, 1, 0, 1, 1, 0, 0, 1])
    assert (r["fixed"], r["broken"], r["n"]) == (1, 3, 10), "HINT: Count 0 -> 1 and 1 -> 0 separately."
    assert r["delta"] == pytest.approx(-0.2), "HINT: delta = (fixed - broken) / n."
    se = math.sqrt((0.4 - 0.04) / 10)
    assert r["ci"] == pytest.approx((-0.2 - 1.96 * se, -0.2 + 1.96 * se)), "HINT: The variance is E[d^2] - E[d]^2 over items, divided by n."
    with pytest.raises(ValueError):
        rg.paired_delta([1, 0], [1])


def test_pairing_ignores_unchanged_items():
    old = [1] * 500 + [0] * 500
    r = rg.paired_delta(old, old)
    assert r["delta"] == 0 and r["ci"] == (0, 0), "HINT: If no item changed, there is no difference to be unsure about."
    new = [0] * 10 + old[10:]
    width = rg.paired_delta(old, new)["ci"]
    assert width[1] - width[0] < 0.015, "HINT: Treating the releases as two independent samples makes this interval about six times wider."


def cross(old_old, new_old, old_new, new_new):
    """Args are pass counts of 100, named release_judge."""
    def v(k):
        return [1] * k + [0] * (100 - k)
    return rg.judge_cross({("old", "old"): v(old_old), ("new", "old"): v(new_old), ("old", "new"): v(old_new), ("new", "new"): v(new_new)})


def test_judge_cross_separates_the_axes():
    c = cross(80, 75, 90, 86)
    assert c["naive"] == pytest.approx(0.06), "HINT: The dashboard changed the release and the judge together."
    assert c["release_effect"] == pytest.approx({"old": -0.05, "new": -0.04}), "HINT: Hold the judge fixed and swap the release."
    assert c["judge_effect"] == pytest.approx({"old": 0.10, "new": 0.11}), "HINT: Hold the outputs fixed and swap the judge."
    assert c["mean"]["new", "old"] == pytest.approx(0.75), "HINT: Keys are (release, judge)."


def test_diagnose():
    hint = "HINT: Judge swap on fixed outputs answers one question. Blinded adjudication answers the other."
    assert rg.diagnose(cross(80, 80, 90, 90), 0.0, 0.03) == "evaluator", hint
    assert rg.diagnose(cross(80, 70, 80, 70), -0.10, 0.03) == "model", hint
    assert rg.diagnose(cross(80, 75, 90, 86), -0.05, 0.03) == "both", hint
    assert rg.diagnose(cross(80, 80, 80, 80), 0.01, 0.03) == "neither", hint
    # The new judge moved on one release only, and the audit sees no model change.
    assert rg.diagnose(cross(80, 80, 80, 88), 0.0, 0.03) == "evaluator", "HINT: A judge can drift on the new outputs only. Look at both releases."


def test_release_gate():
    s = {"bad": {"ci": (-0.30, -0.12)}, "fine": {"ci": (-0.01, 0.03)}, "small": {"ci": (-0.20, 0.10)},
         "worse_but_ok": {"ci": (-0.04, -0.01)}, "extra": {"ci": (-0.5, -0.4)}}
    g = rg.release_gate(s, {"bad": 0.05, "fine": 0.05, "small": 0.05, "worse_but_ok": 0.05, "absent": 0.05})
    assert g["bad"] == "block", "HINT: Even the optimistic end loses more than the margin."
    assert g["fine"] == "pass" and g["worse_but_ok"] == "pass", "HINT: A loss you declared tolerable passes, even when it is real."
    assert g["small"] == "inconclusive", "HINT: This interval allows a loss of 0.20. Lack of evidence is not a pass."
    assert g["absent"] == "inconclusive", "HINT: A declared slice with no data is a gap, not a pass."
    assert "extra" not in g, "HINT: Slices found after looking need fresh data. Judge only the declared ones."


def test_gate_finds_a_planted_slice_and_not_a_null():
    """Large n, so the answer does not hang on luck."""
    def verdicts(effect):
        items = make_releases.make(20_000, 5, effect)
        by = {}
        for it in items:
            by.setdefault(it["slice"], ([], []))
            by[it["slice"]][0].append(it["old"]["gold"])
            by[it["slice"]][1].append(it["new"]["gold"])
        return rg.release_gate({k: rg.paired_delta(*v) for k, v in by.items()}, dict.fromkeys(make_releases.SHARE, 0.05))
    assert verdicts(None) == {"en/stable": "pass", "en/dated": "pass", "vi/stable": "pass", "vi/dated": "block"}, \
        "HINT: Compare matched items inside each slice."
    assert set(verdicts({}).values()) == {"pass"}, "HINT: When nothing changed and n is large, every slice should pass."
