import copy

import pytest

from pinning import (aggregate, input_compatible, manifest_hash, output_compatible, p_stale,
                     reusable_prefix_tokens)
from wire import make_tools


def test_hash():
    tools = make_tools(3)
    reordered_keys = [dict(reversed(list(t.items()))) for t in tools]
    assert manifest_hash(tools) == manifest_hash(reordered_keys), "HINT: canonicalise key order."
    assert manifest_hash(tools) != manifest_hash(tools[::-1]), "HINT: list order reaches the model."
    edited = copy.deepcopy(tools)
    edited[2]["description"] += " "
    assert manifest_hash(tools) != manifest_hash(edited), "HINT: any change to the text must show."


def test_prefix_worked_example():
    tools = make_tools(20)
    swapped = tools[:2] + [tools[3], tools[2]] + tools[4:]
    edited = copy.deepcopy(tools)
    edited[14]["description"] = "new"
    assert reusable_prefix_tokens(tools, tools) == 20_286, "HINT: identical blocks are fully reusable."
    assert reusable_prefix_tokens(tools, swapped) == 2_286, "HINT: reuse ends at the FIRST difference."
    assert reusable_prefix_tokens(tools, edited) == 14_286, "HINT: later matches do not count."


def test_aggregate():
    servers = {"b": [{"name": "search"}], "a": [{"name": "search"}, {"name": "open"}]}
    merged = aggregate(servers)
    assert [t["name"] for t in merged] == ["a.open", "a.search", "b.search"], "HINT: prefix, then sort."
    assert servers["a"][0]["name"] == "search", "HINT: do not modify the inputs."
    for bad in ({"a": [{"name": "x" * 127}]}, {"a b": [{"name": "x"}]}, {"a": [{"name": "x"}, {"name": "x"}]}):
        with pytest.raises(ValueError):
            aggregate(bad)


@pytest.mark.parametrize("rate,expected", [(1 / 86400, 0.0017), (1 / 3600, 0.0405), (1 / 600, 0.213)])
def test_p_stale_table(rate, expected):
    assert p_stale(rate, 300) == pytest.approx(expected, abs=5e-4), "HINT: see the Lesson 38.4 table."


def test_p_stale_zero():
    assert p_stale(0, 300) == 0 and p_stale(1, 0) == 0


BASE = {"type": "object", "required": ["query"], "properties": {
    "query": {"type": "string"}, "limit": {"type": "integer", "maximum": 50},
    "sort": {"type": "string", "enum": ["date", "score"]}}}


def edit(required=("query",), **props):
    return {**BASE, "required": list(required), "properties": {**BASE["properties"], **props}}


def test_input_compatibility_table():
    lang = {"type": "string"}
    assert input_compatible(BASE, edit(lang=lang)), "HINT: old objects are still valid."
    assert input_compatible(BASE, edit(limit={"type": "integer", "maximum": 100})), "HINT: the set widened."
    assert not input_compatible(BASE, edit(required=("query", "lang"), lang=lang)), "HINT: old callers omit it."
    assert not input_compatible(BASE, edit(sort={"type": "string", "enum": ["score"]})), "HINT: 'date' now fails."
    assert not input_compatible(BASE, edit(limit={"type": "integer", "maximum": 10}))
    assert not input_compatible(BASE, edit(query={"type": "integer"}))
    closed = {**BASE, "additionalProperties": False, "properties": {"query": {"type": "string"}}}
    assert not input_compatible(BASE, closed), "HINT: a closed schema rejects what it no longer declares."
    with pytest.raises(ValueError):
        input_compatible(BASE, {**BASE, "pattern": "x"})


def test_output_compatibility():
    old = {"type": "object", "required": ["items"], "properties": {"items": {"type": "array"}}}
    new = {"type": "object", "required": ["items", "next_cursor"],
           "properties": {"items": {"type": "array"}, "next_cursor": {"type": "string"}}}
    assert output_compatible(old, new), "HINT: an open old schema accepts the extra field."
    assert not output_compatible({**old, "additionalProperties": False}, new), "HINT: a closed one does not."
    assert not output_compatible(new, old), "HINT: dropping a promised field breaks consumers."

    def bound(m):
        return {"type": "object", "properties": {"n": {"type": "integer", "maximum": m}}}

    assert not output_compatible(bound(50), bound(100)), "HINT: widening is the wrong direction for outputs."
