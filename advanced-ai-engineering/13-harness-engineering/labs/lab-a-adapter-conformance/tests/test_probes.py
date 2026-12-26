import pytest

import contracts as c
import harness as h
import providers as p

QUIRK_TO_CAP = {"ignores_force": c.FORCED_TOOL, "ignores_strict": c.STRICT_SCHEMA, "no_stop": c.STOP,
                "ignores_system": c.SYSTEM_ROLE, "ignores_seed": c.SEED, "limit_cap": c.OUTPUT_LIMIT,
                "context_window": c.CONTEXT, "no_usage": c.USAGE}


def test_clean_alpha_verifies_everything():
    got = h.probe(h.AlphaAdapter(), p.AlphaServer())
    assert got == {cap: True for cap in c.CAPABILITIES}, f"HINT: false alarms from a probe: {got}"


@pytest.mark.parametrize("quirk,cap", QUIRK_TO_CAP.items())
def test_each_probe_notices_its_feature_being_ignored(quirk, cap):
    got = h.probe(h.AlphaAdapter(), p.AlphaServer(quirks=[quirk]))
    assert [k for k, ok in got.items() if not ok] == [cap], "HINT: would this probe fail if the feature were ignored?"


def test_beta_matrix():
    got = h.probe(h.BetaAdapter(), p.BetaServer())
    assert {k for k, ok in got.items() if not ok} == {c.FORCED_TOOL, c.STRICT_SCHEMA, c.USAGE,
                                                      c.OUTPUT_LIMIT, c.CONTEXT, c.SEED}, \
        "HINT: accepted is not enforced; an emulation that works counts, so does a working rewrite"


@pytest.mark.parametrize("required,verified,missing", [
    ({"tool_calling", "strict_schema", "seed", "usage"}, {"tool_calling", "strict_schema", "usage"}, ("seed",)),
    ({"tool_calling", "strict_schema", "seed", "usage"}, {"tool_calling", "seed", "usage"}, ("strict_schema",)),
    ({"json", "recursive", "parallel_ids", "streaming"}, {"json", "streaming"}, ("parallel_ids", "recursive")),
    ({"a"}, {"a", "b"}, ())])
def test_dispatch_rule(required, verified, missing):
    d = h.decide(required, verified)
    assert (d.action, d.missing) == ("reject" if missing else "dispatch", missing), "HINT: name the missing set"
    assert h.decide(required, verified, True).action == ("degraded" if missing else "dispatch")


def _req(**extra):
    return h.build_request({"task_id": "t", "prompt_version": "v", "max_output_tokens": 20,
                            "temperature": 0.2, "messages": [{"role": "user", "text": "hi"}], **extra})


def test_route_never_falls_back_silently():
    targets = [(h.AlphaAdapter(), p.AlphaServer()), (h.BetaAdapter(), p.BetaServer())]
    matrix = {a.target: h.probe(a, s) for a, s in targets}
    seeded = _req(seed=3)
    assert h.route(seeded, targets, matrix)[0] == 0
    matrix["alpha"] = {**matrix["alpha"], c.SEED: False}
    idx, d = h.route(seeded, targets, matrix)
    assert idx is None and d.action == "reject" and d.missing == (c.SEED,), "HINT: beta answers, but is it compatible?"
    idx, d = h.route(seeded, targets, matrix, allow_degraded=True)
    assert (idx, d.action, d.missing) == (0, "degraded", (c.SEED,))


SCHEMA = {"type": "object", "properties": {"a": {"type": "number"}}}
FULL = dict(tools=[{"name": "f", "schema": SCHEMA}], forced_tool="f", output_schema=SCHEMA,
            strict_schema=True, stop=["END"], seed=1,
            messages=[{"role": "system", "text": "sys text"}, {"role": "user", "text": "hi"}])


def test_statuses_for_a_faithful_target():
    req = _req(**FULL)
    eff = h.AlphaAdapter().compile(req)
    got = h.field_statuses(req, eff, {cap: True for cap in c.CAPABILITIES})
    assert got == {"system": "preserved", "forced_tool": "renamed", "strict_schema": "renamed",
                   "stop": "renamed", "max_output_tokens": "preserved", "temperature": "preserved",
                   "seed": "preserved"}, f"HINT: compare wire key and value: {got}"


def test_statuses_catch_weakened_dropped_emulated_transformed():
    req = _req(**FULL)
    ok = {cap: True for cap in c.CAPABILITIES}
    eff = h.BetaAdapter().compile(req)
    got = h.field_statuses(req, eff, {**ok, c.STRICT_SCHEMA: False})
    assert (got["system"], got["stop"], got["strict_schema"], got["temperature"]) == \
           ("transformed", "emulated", "weakened", "renamed"), f"HINT: {got}"
    import json
    body = json.loads(h.AlphaAdapter().compile(req).body)
    body["function_call"] = "auto"
    del body["response_schema"]["strict"]
    del body["seed"]
    body["max_output_tokens"] = 16
    bad = c.EffectiveRequest("alpha", "x", json.dumps(body).encode())
    got = h.field_statuses(req, bad, ok)
    assert (got["forced_tool"], got["strict_schema"], got["seed"], got["max_output_tokens"]) == \
           ("weakened", "dropped", "dropped", "weakened"), f"HINT: read the bytes, not the request: {got}"


def test_unused_features_are_not_reported():
    req = _req()
    got = h.field_statuses(req, h.AlphaAdapter().compile(req), {cap: True for cap in c.CAPABILITIES})
    assert set(got) == {"max_output_tokens", "temperature"}
