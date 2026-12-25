import copy
import json
import pathlib

import pytest

import gate
import manifest as mf
from world import BASELINE

CATALOG = json.loads((pathlib.Path(__file__).parents[1] / "fixtures" / "catalog.json").read_text())


def change(**kw):
    m = copy.deepcopy(BASELINE)
    m.update(kw)
    return m


def test_digest_ignores_key_order_but_not_values():
    reordered = dict(reversed(list(BASELINE.items())))
    reordered["params"] = {"top_k": None, "temperature": 1.0}
    same = change(params={"temperature": 1.0, "top_k": None})
    assert mf.digest(reordered) == mf.digest(same), "HINT: one configuration must have one serialisation."
    for f in mf.FIELDS:
        other = change(**{f: {"temperature": 0.2} if f == "params" else BASELINE[f] + "x"})
        assert mf.digest(other) != mf.digest(BASELINE), f"HINT: is `{f}` part of the identity?"


def test_digest_refuses_incomplete_manifest():
    partial = change()
    del partial["parser"]
    with pytest.raises(ValueError):
        mf.digest(partial)
    with pytest.raises(ValueError):
        mf.digest(change(extra="x"))


def test_diff_and_types():
    new = change(parser="parser-2", model="synth-b-20260301", demos="demos-2")
    assert mf.diff(BASELINE, new) == ["model", "demos", "parser"], "HINT: report fields in FIELDS order."
    assert mf.change_types(BASELINE, new) == {"model", "prompt", "parser"}


def test_deprecated_parameter_blocks_only_non_default():
    bad = change(model="synth-b-20260301", params={"temperature": 0.2})
    ok = change(model="synth-b-20260301", params={"temperature": 1.0})
    assert gate.check_request(bad, CATALOG, "2026-06-01") == ["param:temperature"], \
        "HINT: which targets refuse this value?"
    assert gate.check_request(ok, CATALOG, "2026-06-01") == [], \
        "HINT: Lesson 17.1 says non-default values are refused."
    old_target = change(params={"temperature": 0.2})
    assert gate.check_request(old_target, CATALOG, "2026-06-01") == []


def test_retirement_boundary_and_capability():
    assert "retired" not in gate.check_request(change(), CATALOG, "2026-11-30")
    assert "retired" in gate.check_request(change(), CATALOG, "2026-12-01"), \
        "HINT: requests fail from the retirement date itself."
    c = change(model="synth-c-20260501")
    assert gate.check_request(c, CATALOG, "2026-06-01") == ["capability:structured_output"]
    assert gate.check_request(change(model="nope"), CATALOG, "2026-06-01") == ["unknown_model"]


def test_alias_is_flagged_and_still_checked():
    m = change(model="synth-latest", params={"temperature": 0.2})
    assert gate.check_request(m, CATALOG, "2026-06-01") == ["alias", "param:temperature"], \
        "HINT: an alias is unpinned AND points at a real target with its own rules."


def test_gate_and_forced_deadline():
    new = change(model="synth-b-20260301")
    r = gate.compatibility_gate(BASELINE, new, CATALOG, "2026-10-01")
    assert r == {"pass": True, "violations": [], "forced_deadline": "2026-12-01"}, \
        "HINT: whose lifecycle date forces this change?"
    far = gate.compatibility_gate(BASELINE, new, CATALOG, "2026-01-01")
    assert far["forced_deadline"] is None
    bad = gate.compatibility_gate(BASELINE, change(model="synth-latest"), CATALOG, "2026-10-01")
    assert not bad["pass"]
