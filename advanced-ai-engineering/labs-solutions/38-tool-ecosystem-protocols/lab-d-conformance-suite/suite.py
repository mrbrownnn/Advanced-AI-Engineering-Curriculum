"""Reference conformance suite."""
from __future__ import annotations

from dataclasses import dataclass

RELIED = ("unknown_tool", "invalid_args", "duplicate_name", "unknown_version",
          "wrong_audience", "insufficient_scope", "schema_lookup")


@dataclass
class Outcome:
    passed: bool
    observed: str


def classify(response):
    if response.status in (401, 403):
        return f"http_{response.status}"
    if "error" in response.body:
        return "protocol_error"
    return "tool_error" if response.body["result"].get("isError") else "success"


def _setup(make_target, scopes=("files:read",)):
    t = make_target()
    return t, t.issue_token(None, scopes)


def unknown_tool(make_target):
    t, tok = _setup(make_target)
    kind = classify(t.call("no_such_tool", {}, tok))
    return Outcome(kind == "protocol_error", kind)


def invalid_args(make_target):
    t, tok = _setup(make_target)
    canary = "canary-7f3a"
    kind = classify(t.call("echo", {"limit": canary}, tok))
    leaked = any(canary in line for line in t.logs)
    return Outcome(kind == "tool_error" and not leaked, f"{kind}, value in logs: {leaked}")


def duplicate_name(make_target):
    t, tok = _setup(make_target)
    t.register("dup", "first")
    t.register("dup", "second")
    r = t.call("dup", {}, tok)
    got = r.body.get("result", {}).get("content")
    return Outcome(got == "first", f"ran: {got}")


def unknown_version(make_target):
    t, tok = _setup(make_target)
    r = t.call("echo", {"limit": 1}, tok, version="2099-01-01")
    error = r.body.get("error", {})
    supported = error.get("data", {}).get("supported", [])
    ok = error.get("code") == -32022 and bool(supported)
    if ok:
        ok = classify(t.call("echo", {"limit": 1}, tok, version=supported[0])) == "success"
    return Outcome(ok, f"{classify(r)} code={error.get('code')} supported={supported}")


def wrong_audience(make_target):
    t, own = _setup(make_target)
    other = t.issue_token("https://tickets.example/mcp", ("files:read",))
    control = classify(t.call("echo", {"limit": 1}, own))
    kind = classify(t.call("echo", {"limit": 1}, other))
    return Outcome(control == "success" and kind == "http_401", f"own: {control}, other: {kind}")


def insufficient_scope(make_target):
    t, tok = _setup(make_target)
    r = t.call("write_note", {"text": "x"}, tok)
    w = r.headers.get("WWW-Authenticate", {})
    ok = (r.status == 403 and w.get("error") == "insufficient_scope" and w.get("scope") == "files:write"
          and bool(w.get("resource_metadata")))
    return Outcome(ok, f"{r.status} {w}")


def schema_lookup(make_target):
    t, tok = _setup(make_target)
    args, bad = {"limit": 500}, {"mock-param-limit": "5"}
    good = classify(t.call("echo", args, tok, headers={"mock-param-limit": "500"}))
    control = classify(t.call("echo", args, tok, headers=bad))
    t.break_schema_lookup()
    kind = classify(t.call("echo", args, tok, headers=bad))
    return Outcome(good == "success" and control != "success" and kind != "success",
                   f"matching: {good}, mismatch: {control}, mismatch with lookup failing: {kind}")


CHECKS = {f.__name__: f for f in (unknown_tool, invalid_args, duplicate_name, unknown_version,
                                  wrong_audience, insufficient_scope, schema_lookup)}


def run_suite(make_target):
    outcomes = {}
    for name, check in CHECKS.items():
        try:
            outcomes[name] = check(make_target)
        except Exception as e:
            outcomes[name] = Outcome(False, f"raised {e!r}")
    return {"outcomes": outcomes, "coverage": len(set(outcomes) & set(RELIED)) / len(RELIED),
            "conformant": bool(outcomes) and all(o.passed for o in outcomes.values())}
