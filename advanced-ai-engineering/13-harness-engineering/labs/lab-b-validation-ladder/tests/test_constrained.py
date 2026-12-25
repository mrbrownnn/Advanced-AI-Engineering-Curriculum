import json
import pathlib
import random

import pytest

import constrained as cd
import schema as js
import toy_model as tm

CASES = tm.load_cases(pathlib.Path(__file__).parents[1] / "fixtures" / "cases.json")


def universe(case):
    return [x["text"] for x in case["candidates"]]


def build(name, backend=cd.NARROW):
    case = CASES[name]
    return case, cd.Compiler().compile(case["schema"], universe(case), backend), tm.ToyModel(case)


def samples(model, grammar, n=300, **kw):
    rng = random.Random(0)
    return [cd.generate(model, rng, grammar, **kw) for _ in range(n)]


@pytest.mark.parametrize("name", ["transfer", "priority", "contact", "tree", "profile", "due", "toolset"])
def test_supported_schema_is_always_satisfied(name):
    case, grammar, model = build(name)
    for o in samples(model, grammar):
        assert o.finish == "eos" and js.validate(json.loads(o.text), case["schema"]) == [], \
            f"HINT: a mask must keep every prefix completable; got {o.text!r}"


def test_grammar_does_not_fix_meaning():
    case, grammar, model = build("transfer")
    texts = {o.text for o in samples(model, grammar)}
    assert '{"amount": -10, "account": "B"}' in texts, "HINT: what does the schema actually forbid?"


def test_unenforced_keywords_are_reported_and_leak():
    case, grammar, model = build("quantity")
    assert grammar.ignored == {"exclusiveMinimum"}
    assert any(js.validate(json.loads(o.text), case["schema"]) for o in samples(model, grammar))
    case, grammar, model = build("quantity", cd.WIDE)
    assert grammar.ignored == set()
    assert not any(js.validate(json.loads(o.text), case["schema"]) for o in samples(model, grammar))


@pytest.mark.parametrize("name,error", [("impossible", cd.EmptyLanguage), ("no_choice", cd.EmptyLanguage),
                                        ("unevaluated", js.UnsupportedKeyword)])
def test_reject_before_dispatch(name, error):
    with pytest.raises(error):
        build(name)


def test_cache():
    comp, case = cd.Compiler(), CASES["quantity"]
    a = comp.compile(case["schema"], universe(case), cd.NARROW)
    assert comp.compile(case["schema"], universe(case), cd.NARROW) == a and comp.hits == 1
    assert comp.compile(case["schema"], universe(case), cd.WIDE) != a, "HINT: what belongs in a cache key?"


def test_truncation_survives_the_grammar():
    case, grammar, model = build("transfer")
    out = samples(model, grammar, n=20, max_tokens=5)
    assert all(o.finish == "length" and o.tokens == 5 for o in out), "HINT: a grammar cannot add output budget"


def test_mask_renormalises_and_forces():
    assert cd.apply_mask({"a": 0.2, "b": 0.6, "c": 0.2}, {"a", "c"}) == pytest.approx({"a": 0.5, "c": 0.5})
    assert cd.apply_mask({"b": 1.0}, {"a", "c"}) == pytest.approx({"a": 0.5, "c": 0.5})
