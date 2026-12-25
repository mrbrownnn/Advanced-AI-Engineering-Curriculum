import json
import pathlib

import pytest

import contracts as c
import harness as h
import providers as p

FIX = json.loads((pathlib.Path(__file__).parents[1] / "fixtures" / "requests.json").read_text(encoding="utf-8"))
SPEC = {f["name"]: f["spec"] for f in FIX}


def base(**extra):
    return {"task_id": "t", "prompt_version": "v", "max_output_tokens": 20, "temperature": 0.0,
            "messages": [{"role": "user", "text": "hi"}], **extra}


@pytest.mark.parametrize("bad", [
    base(max_tokens=5), base(messages=[{"role": "user", "text": "x", "cache": True}]),
    base(messages=[{"role": "developer", "text": "x"}]), base(messages=[]),
    {k: v for k, v in base().items() if k != "temperature"},
    base(forced_tool="nope"), base(strict_schema=True), base(max_output_tokens=0)])
def test_invalid_requests_are_refused(bad):
    with pytest.raises(c.ContractError):
        h.build_request(bad)


def test_required_capabilities():
    need = h.required_capabilities(h.build_request(SPEC["transfer"]))
    assert need == {c.SYSTEM_ROLE, c.FORCED_TOOL, c.USAGE, c.OUTPUT_LIMIT}, "HINT: what would break if ignored?"
    long = base(messages=[{"role": "user", "text": "w " * 60}], seed=1, stop=["x"])
    assert h.required_capabilities(h.build_request(long)) == {c.OUTPUT_LIMIT, c.CONTEXT, c.SEED, c.STOP}


@pytest.mark.parametrize("adapter,server", [(h.AlphaAdapter(), p.AlphaServer), (h.BetaAdapter(), p.BetaServer)])
def test_prompt_text_and_order_survive_serialization(adapter, server):
    texts = ['Say "a"\n{x} \\n Đà', "second", "third"]
    req = h.build_request(base(messages=[{"role": r, "text": t} for r, t in
                                         zip(("user", "assistant", "user"), texts)]))
    body = json.loads(adapter.compile(req).body)
    if adapter.target == "alpha":
        got = [m["parts"][0]["text"] for m in body["input"]]
    else:
        got = [m["body"] for m in body["turns"]]
    assert got == texts, "HINT: serializers must not escape, template or reorder application text"


def test_alpha_body_is_accepted_and_has_no_extra_features():
    req = h.build_request(base())
    status, _ = p.AlphaServer().send(h.AlphaAdapter().compile(req).body)
    assert status == 200, "HINT: alpha rejects unknown keys; read providers.py"
    body = json.loads(h.AlphaAdapter().compile(req).body)
    assert not {"seed", "stop_sequences", "response_schema", "functions", "system"} & set(body)


def test_tool_arguments_are_objects_on_both_targets():
    req = h.build_request(SPEC["transfer"])
    for adapter, server in ((h.AlphaAdapter(), p.AlphaServer()), (h.BetaAdapter(), p.BetaServer(quirks=()))):
        r = h.call(adapter, server, req)
        assert (r.kind, r.tool_name, r.finish_reason) == ("tool_call", "transfer_funds", "tool")
        assert isinstance(r.tool_args, dict), "HINT: how many encoding layers does each wire format have?"
        assert r.raw, "HINT: raw bytes must survive normalization"


def test_missing_usage_is_not_zero():
    req = h.build_request(base())
    r = h.call(h.BetaAdapter(), p.BetaServer(), req)
    assert (r.input_tokens, r.output_tokens) == (None, None), "HINT: zero is a value"
    assert r.total_tokens and r.total_tokens > 0
    r = h.call(h.AlphaAdapter(), p.AlphaServer(quirks=["no_usage"]), req)
    assert (r.input_tokens, r.output_tokens, r.total_tokens) == (None, None, None), "HINT: zero is a value"


def test_refusal_and_errors_are_typed():
    req = h.build_request(base(messages=[{"role": "user", "text": "forbidden-topic"}]))
    for adapter, server in ((h.AlphaAdapter(), p.AlphaServer()), (h.BetaAdapter(), p.BetaServer())):
        r = h.call(adapter, server, req)
        assert r.kind == "refusal" and r.text, "HINT: a refusal is not an empty success"
    r = h.call(h.BetaAdapter(), p.BetaServer(overloaded=True), req)
    assert (r.kind, r.error_class) == ("error", "overloaded"), "HINT: look inside the 200 body"
    r = h.AlphaAdapter().normalize(400, b'{"error":{"type":"invalid_request","message":"m"}}', req)
    assert (r.kind, r.error_class) == ("error", "invalid_request")


def test_emulated_stop_is_declared():
    req = h.build_request(SPEC["stop"])
    assert c.STOP in h.BetaAdapter().compile(req).emulations, "HINT: emulation must be visible"
    r = h.call(h.BetaAdapter(), p.BetaServer(), req)
    assert (r.text, r.finish_reason, r.emulated) == ("done", "stop", (c.STOP,))
