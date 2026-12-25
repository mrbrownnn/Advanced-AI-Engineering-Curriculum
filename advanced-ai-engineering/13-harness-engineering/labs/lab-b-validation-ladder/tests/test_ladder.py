import json

import pytest

import ladder
import schema as js

PERMISSIVE = {"$schema": "https://json-schema.org/draft/2020-12/schema", "type": "object",
              "properties": {"amount": {"type": "number"}, "account": {"type": "string"}},
              "required": ["amount", "account"], "additionalProperties": False}


def run(text, schema=PERMISSIVE, **extra):
    checks = {"invariant": lambda o: o["amount"] > 0, "evidence": lambda o: None,
              "authority": lambda o: o["account"] in ["A"], **extra}
    return ladder.run_ladder(text, schema, **checks)


@pytest.mark.parametrize("amount,account,invariant,authority", [
    (-10, "B", "fail", "fail"), (10, "B", "pass", "fail"), (-10, "A", "fail", "pass"), (10, "A", "pass", "pass")])
def test_worked_table(amount, account, invariant, authority):
    r = run(json.dumps({"amount": amount, "account": account}))
    s = r["stages"]
    assert (s["parse"], s["schema"], s["invariant"], s["authority"]) == ("pass", "pass", invariant, authority), \
        "HINT: change one input at a time; stages 3-5 read different artifacts"
    assert s["evidence"] == "not_evaluated", "HINT: not evaluable is not a pass"
    expect = "invariant" if invariant == "fail" else "authority" if authority == "fail" else None
    assert r["first_failure"] == expect


@pytest.mark.parametrize("text,stage", [
    ('{"amount": "10", "account": "A"}', "schema"),
    ('{"amount": 10, "account": "A", "memo": "x"}', "schema"),
    ('{"amount": 0, "account": "A"}', "invariant"),
    ('{"arguments": "{\\"amount\\": 5, \\"account\\": \\"A\\"}"}', "schema"),
    ('{\\"amount\\": -10, \\"account\\": \\"B\\"}', "parse"),
    ('{"amount": NaN, "account": "A"}', "parse"),
    ('{"amount": true, "account": "A"}', "schema")])
def test_first_failing_stage(text, stage):
    assert run(text)["first_failure"] == stage, "HINT: which input did the first failing stage read?"


def test_envelope_is_one_layer():
    env = '{"arguments": "{\\"amount\\": 5, \\"account\\": \\"A\\"}"}'
    assert run(ladder.decode_envelope(env))["first_failure"] is None
    for bad in ('{"arguments": {"amount": 5}}', '{"x": 1}', "[1]", "nope"):
        with pytest.raises(ladder.LayerError):
            ladder.decode_envelope(bad)


def test_effect_only_after_everything_else():
    seen = []

    def effect(o):
        seen.append(o)
        return False
    assert run('{"amount": -1, "account": "A"}', effect=effect)["stages"]["effect"] == "not_evaluated" and not seen, \
        "HINT: nothing is dispatched after a failed stage"
    assert run('{"amount": 1, "account": "A"}', effect=effect)["first_failure"] == "effect"


def test_unsupported_keywords_never_pass():
    schema = {"type": "object", "properties": {"format": {"type": "string"},
              "a": {"anyOf": [{"type": "integer", "multipleOf": 2}]}}, "unevaluatedProperties": False}
    assert js.unsupported_keywords(schema) == {"multipleOf", "unevaluatedProperties"}, \
        "HINT: nested sub-schemas count, property names do not"
    with pytest.raises(js.UnsupportedKeyword):
        js.validate({}, schema)
    r = run('{"amount": 1, "account": "A"}', {"type": "object", "unevaluatedProperties": False})
    assert r["first_failure"] == "schema" and "unevaluatedProperties" in " ".join(r["errors"])


@pytest.mark.parametrize("instance,schema,ok", [
    (1.0, {"type": "integer"}, True), (True, {"type": "integer"}, False), (True, {"enum": [1]}, False),
    ("soon", {"type": "string", "format": "date"}, True), (0, {"exclusiveMinimum": 0}, False),
    (0, {"minimum": 0}, True), ("xABCx", {"pattern": "ABC"}, True), ("abcd", {"maxLength": 3}, False),
    ({"a": 1}, {"additionalProperties": False}, False), ([1, "x"], {"items": {"type": "integer"}}, False),
    ({"n": {"n": {"n": 3}}}, {"$ref": "#/$defs/t", "$defs": {"t": {"type": "object",
        "properties": {"n": {"anyOf": [{"type": "integer"}, {"$ref": "#/$defs/t"}]}}}}}, True),
    ({"n": {"n": "x"}}, {"$ref": "#/$defs/t", "$defs": {"t": {"type": "object",
        "properties": {"n": {"anyOf": [{"type": "integer"}, {"$ref": "#/$defs/t"}]}}}}}, False)])
def test_validator(instance, schema, ok):
    assert (js.validate(instance, schema) == []) is ok, "HINT: check the Draft 2020-12 meaning of this keyword"


def test_format_can_be_asserted():
    assert js.validate("soon", {"format": "date"}, assert_format=True)


@pytest.mark.parametrize("raw,fixed", [
    ('Sure! {"a": 1,}', '{"a": 1}'), ('```json\n{"a": [1, 2,]}\n```', '{"a": [1, 2]}'),
    ('{"a": "keep ,} and ,] here"}', '{"a": "keep ,} and ,] here"}'), ("no json here", "no json here"),
    ('{"a": -10}', '{"a": -10}')])
def test_repair(raw, fixed):
    assert ladder.repair(raw) == fixed, "HINT: repair syntax only; strings are data"
