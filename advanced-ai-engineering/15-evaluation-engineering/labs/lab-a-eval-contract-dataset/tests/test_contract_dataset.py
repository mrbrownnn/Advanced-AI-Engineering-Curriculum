import dataclasses as dc

import numpy as np
import pytest

import worlda
from contract import contract_hash, design_effect, effective_n, validate_contract
from dataset import build_manifest, is_leaked, normalize_text, similarity


def manifest(world, contract=None):
    return build_manifest(world.items, contract or worlda.contract(), worlda.AS_OF_DAY,
                          worlda.RESULTS_DAY, world.exclusion_requests)


def item(i, text=None, user=None, day=999, split="dev", answer="zz"):
    return worlda.Item(i, user or i, text or f"{i} alpha{i} beta{i} gamma{i}", answer, (), split, day, 1, 0)


def test_design_effect_worked_examples():
    assert design_effect(5, 0.6) == pytest.approx(3.4), "HINT: sum variances and covariances inside one block."
    assert effective_n(100, 5, 0.6) == pytest.approx(147.06, abs=0.01)
    assert effective_n(40, 6, 0.3) == pytest.approx(96), "HINT: 240 rows are not 240 independent rows."
    assert effective_n(100, 5, 1.0) == pytest.approx(100) and effective_n(100, 5, 0.0) == pytest.approx(500)


def test_contract_validation():
    good = worlda.contract()
    assert validate_contract(good) == [], "HINT: a threshold of 0 is a real threshold."
    for key in good:
        bad = {k: v for k, v in good.items() if k != key}
        assert any(p.startswith(key) for p in validate_contract(bad)), f"HINT: {key} must be declared."
    bad = dict(good, target_shares={"none": 0.6, "L": 0.2})
    assert any(p.startswith("target_shares") for p in validate_contract(bad)), "HINT: do the shares sum to one?"


def test_contract_hash():
    c = worlda.contract()
    assert contract_hash(c) == contract_hash(dict(reversed(list(c.items())))), "HINT: key order is not content."
    assert contract_hash(c) != contract_hash(dict(c, max_age_days=90)), "HINT: a changed rule is a new contract."


def test_text_rules():
    assert normalize_text("  Hello,   WORLD!! ") == "hello world"
    assert similarity("a b c d e", "A, b c d e!") == 1.0, "HINT: compare normalized text."
    assert similarity("a b c d e", "f g h i j") == 0.0
    assert is_leaked(item("q", text="the code is blue7 ok", answer="Blue7"))
    assert not is_leaked(item("q", text="the code is blue77 ok", answer="blue7")), "HINT: match whole words."


def test_manifest_reasons():
    words = " ".join(f"k{i}" for i in range(22))
    items = [
        item("a", text=words, day=900), item("b", text=words.upper(), day=950),
        item("c", text=words.replace("k7 ", "zzz "), day=960),
        item("old", day=worlda.AS_OF_DAY - 181), item("edge", day=worlda.AS_OF_DAY - 180),
        item("leak", text="please say pineapple now", answer="pineapple"),
        item("h", text=" ".join(f"m{i}" for i in range(22)), split="holdout", day=850),
        item("d", text=" ".join(f"m{i}" for i in range(22)), day=990),
    ]
    items += [item(f"u{k}", user="heavy", day=900 + k) for k in range(7)]
    m = build_manifest(items, worlda.contract(), worlda.AS_OF_DAY, worlda.RESULTS_DAY, [])
    ex = m["excluded"]
    assert ex.get("b") == "duplicate" and "a" in m["included"], "HINT: keep the earliest capture."
    assert ex.get("c") == "duplicate", "HINT: one changed word is still the same question."
    assert ex.get("old") == "stale" and "edge" in m["included"]
    assert ex.get("leak") == "leakage"
    assert ex.get("h") == "leakage" and "d" in m["included"], "HINT: which split is supposed to be unseen?"
    assert sorted(k for k, v in ex.items() if v == "user_cap") == ["u5", "u6"]
    assert m["lineage"]["a"] == ["b", "c"], "HINT: record what each kept item absorbed."
    assert len(m["included"]) + len(ex) == len(items), "HINT: every item is in or out, never silently gone."


def test_exclusions_after_results_are_refused():
    items = [item("a"), item("b")]
    req = [{"item_id": "a", "reason": "r", "requested_day": worlda.RESULTS_DAY},
           {"item_id": "b", "reason": "r", "requested_day": worlda.RESULTS_DAY + 1}]
    m = build_manifest(items, worlda.contract(), worlda.AS_OF_DAY, worlda.RESULTS_DAY, req)
    assert m["excluded"] == {"a": "pre_registered_exclusion"}, "HINT: when was each request made?"
    assert m["rejected_exclusions"] == ["b"] and m["included"] == ["b"]


def test_manifest_ignores_order_and_outcomes():
    w = worlda.inject(worlda.generate(3), "duplicates")
    base = manifest(w)
    rng = np.random.default_rng(0)
    shuffled = worlda.World([w.items[i] for i in rng.permutation(len(w.items))], [], 0.0)
    assert manifest(shuffled)["hash"] == base["hash"], "HINT: membership must not depend on row order."
    flipped = worlda.World([dc.replace(i, outcome_a=i.outcome_b, outcome_b=i.outcome_a) for i in w.items], [], 0.0)
    assert manifest(flipped)["included"] == base["included"], "HINT: membership must not look at results."
    assert manifest(w, dict(worlda.contract(), max_age_days=90))["hash"] != base["hash"]


@pytest.mark.parametrize("fault", ["duplicates", "near_duplicates", "stale", "leakage", "post_hoc_exclusion"])
def test_injected_fault_does_not_move_membership(fault):
    for seed in (1, 2):
        clean = worlda.generate(seed)
        dirty = worlda.inject(clean, fault, seed)
        assert manifest(dirty)["included"] == manifest(clean)["included"], (
            f"HINT: the {fault} rows survived, or clean rows were lost. Read the exclusion reasons.")
