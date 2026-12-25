"""Canonical request, two adapters, capability probes and the dispatch rule.

Wire formats are documented in providers.py. Capability names are in contracts.py.
"""
from __future__ import annotations

import dataclasses
import json

import contracts as c

_ROLES = ("system", "user", "assistant")


def _need(cond, message):
    if not cond:
        raise c.ContractError(message)


def build_request(spec: dict) -> c.CanonicalRequest:
    """Turn an application dict into a CanonicalRequest.

    Keys are the CanonicalRequest field names. messages is a list of {role, text};
    tools is a list of {name, schema}. Raise c.ContractError for: an unknown key at any
    level of spec, messages or tools; a missing task_id, prompt_version, messages,
    max_output_tokens or temperature (no silent defaults for these); an unknown role;
    empty messages; max_output_tokens < 1; forced_tool that names no tool;
    strict_schema without output_schema. Message text is kept byte for byte.
    """
    names = {f.name for f in dataclasses.fields(c.CanonicalRequest)}
    _need(set(spec) <= names, f"unknown fields {sorted(set(spec) - names)}")
    for key in ("task_id", "prompt_version", "messages", "max_output_tokens", "temperature"):
        _need(key in spec, f"missing {key}")
    _need(spec["messages"], "no messages")
    for m in spec["messages"]:
        _need(set(m) == {"role", "text"} and m["role"] in _ROLES, f"bad message {m}")
    for t in spec.get("tools", []):
        _need(set(t) == {"name", "schema"}, f"bad tool {t}")
    values = dict(spec)
    values["messages"] = tuple(c.Message(**m) for m in spec["messages"])
    values["tools"] = tuple(c.Tool(**t) for t in spec.get("tools", []))
    values["stop"] = tuple(spec.get("stop", ()))
    req = c.CanonicalRequest(**values)
    _need(req.max_output_tokens >= 1, "max_output_tokens")
    _need(req.forced_tool is None or req.forced_tool in [t.name for t in req.tools], "forced_tool")
    _need(not req.strict_schema or req.output_schema is not None, "strict without schema")
    return req


def required_capabilities(req: c.CanonicalRequest) -> set:
    """C_req: capabilities whose absence would change this request's contract.

    A system message needs SYSTEM_ROLE; forced_tool, strict_schema, stop, seed and
    require_usage need their capability. Every request needs OUTPUT_LIMIT. A history
    of more than 40 whitespace words (all messages together) needs CONTEXT.
    """
    need = {c.OUTPUT_LIMIT}
    if any(m.role == "system" for m in req.messages):
        need.add(c.SYSTEM_ROLE)
    for flag, cap in ((req.forced_tool, c.FORCED_TOOL), (req.strict_schema, c.STRICT_SCHEMA),
                      (req.stop, c.STOP), (req.require_usage, c.USAGE)):
        if flag:
            need.add(cap)
    if req.seed is not None:
        need.add(c.SEED)
    if sum(len(m.text.split()) for m in req.messages) > 40:
        need.add(c.CONTEXT)
    return need


def _encode(body: dict) -> bytes:
    return json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode()


class AlphaAdapter:
    target = "alpha"
    version = "alpha-adapter-1"

    def compile(self, req: c.CanonicalRequest) -> c.EffectiveRequest:
        """Translate to alpha's wire format. System text goes in `system`.

        Optional features that the request does not use must be absent from the body.
        """
        body = {"model": "alpha-1", "max_output_tokens": req.max_output_tokens,
                "temperature": req.temperature,
                "input": [{"role": m.role, "parts": [{"type": "text", "text": m.text}]}
                          for m in req.messages if m.role != "system"]}
        system = "\n".join(m.text for m in req.messages if m.role == "system")
        if system:
            body["system"] = system
        if req.tools:
            body["functions"] = [{"name": t.name, "parameters": t.schema} for t in req.tools]
            body["function_call"] = {"name": req.forced_tool} if req.forced_tool else "auto"
        if req.output_schema is not None:
            body["response_schema"] = {"schema": req.output_schema, "strict": req.strict_schema}
        if req.stop:
            body["stop_sequences"] = list(req.stop)
        if req.seed is not None:
            body["seed"] = req.seed
        return c.EffectiveRequest(self.target, self.version, _encode(body))

    def normalize(self, status: int, body: bytes, req: c.CanonicalRequest) -> c.NormalizedResponse:
        """Map an alpha response to the stable type. Keep the raw bytes.

        HTTP errors become kind="error" with error_class=error.type. A refusal is
        kind="refusal" (reason in text). Function arguments are a JSON string.
        stop_reason maps to "end", "stop", "length", "tool". Unreported usage stays None.
        """
        data = json.loads(body)
        if status != 200:
            return c.NormalizedResponse("error", body, error_class=data["error"]["type"])
        item = data["output"][0]
        usage = data.get("usage") or {}
        finish = {"end": "end", "stop_sequence": "stop", "max_tokens": "length", "tool": "tool"}
        common = dict(raw=body, finish_reason=finish[data["stop_reason"]],
                      input_tokens=usage.get("input_tokens"), output_tokens=usage.get("output_tokens"))
        if usage:
            common["total_tokens"] = common["input_tokens"] + common["output_tokens"]
        if item["type"] == "function_call":
            return c.NormalizedResponse("tool_call", tool_name=item["name"],
                                        tool_args=json.loads(item["arguments"]), **common)
        if item["type"] == "refusal":
            return c.NormalizedResponse("refusal", text=item["reason"], **common)
        return c.NormalizedResponse("text", text=item["text"], **common)


class BetaAdapter:
    target = "beta"
    version = "beta-adapter-1"

    def compile(self, req: c.CanonicalRequest) -> c.EffectiveRequest:
        """Translate to beta's wire format.

        beta ignores `sys` turns, so put the system text before the first user turn
        (followed by a blank line). beta has no dependable stop field: emulate stop in
        normalize() and declare c.STOP in `emulations`. Still send forced tool choice,
        strict schema and seed when requested: probes decide whether they work.
        """
        system = "\n".join(m.text for m in req.messages if m.role == "system")
        turns = []
        for m in req.messages:
            if m.role == "system":
                continue
            text = m.text
            if system and m.role == "user":
                text, system = system + "\n\n" + text, ""
            turns.append({"speaker": "human" if m.role == "user" else "bot", "body": text})
        body = {"deployment": "beta-7", "turns": turns, "limit": req.max_output_tokens,
                "heat": req.temperature}
        if req.tools:
            body["tool_list"] = [{"tool_name": t.name, "args_schema": t.schema} for t in req.tools]
            body["tool_mode"] = {"force": req.forced_tool} if req.forced_tool else "auto"
        if req.output_schema is not None:
            body["format"] = {"json_schema": req.output_schema, "strict": req.strict_schema}
        if req.seed is not None:
            body["seed"] = req.seed
        return c.EffectiveRequest(self.target, self.version, _encode(body),
                                  (c.STOP,) if req.stop else ())

    def normalize(self, status: int, body: bytes, req: c.CanonicalRequest) -> c.NormalizedResponse:
        """Map a beta response to the stable type. Keep the raw bytes.

        A `problem` body is an error even with HTTP 200. `declined` is a refusal, not
        empty text. args is already an object. meter.total fills total_tokens only.
        Apply the emulated stop here: cut at the earliest stop string, set
        finish_reason="stop" and emulated=(c.STOP,) only if something was cut.
        """
        data = json.loads(body)
        if "problem" in data:
            return c.NormalizedResponse("error", body, error_class=data["problem"]["code"])
        choice = data["choices"][0]
        msg = choice["message"]
        finish = {"done": "end", "halted": "stop", "length": "length", "tool": "tool"}[choice["finish"]]
        total = (data.get("meter") or {}).get("total")
        if msg["declined"]:
            return c.NormalizedResponse("refusal", body, text=msg["declined"],
                                        finish_reason=finish, total_tokens=total)
        if msg["calls"]:
            call = msg["calls"][0]
            return c.NormalizedResponse("tool_call", body, tool_name=call["fn"], tool_args=call["args"],
                                        finish_reason=finish, total_tokens=total)
        text, emulated = msg["text"], ()
        hits = [text.index(s) for s in req.stop if s in text]
        if hits:
            text, finish, emulated = text[: min(hits)], "stop", (c.STOP,)
        return c.NormalizedResponse("text", body, text=text, finish_reason=finish,
                                    total_tokens=total, emulated=emulated)


def call(adapter, server, req: c.CanonicalRequest) -> c.NormalizedResponse:
    """One attempt: compile, send the exact bytes, normalize."""
    status, body = server.send(adapter.compile(req).body)
    return adapter.normalize(status, body, req)


def probe(adapter, server) -> dict:
    """Exercise each capability and return {capability name: bool} for all of CAPABILITIES.

    Rule: a probe must FAIL if the target ignores the feature. HTTP success and an
    accepted field prove nothing. Go through adapter and server with build_request.
    A capability the adapter emulates counts as verified if the emulated behaviour is
    observed (the emulation is visible in EffectiveRequest.emulations).
    """
    def run(text, history=(), **extra):
        spec = {"task_id": "probe", "prompt_version": "p1", "max_output_tokens": 100,
                "temperature": 0.0, "messages": [*history, {"role": "user", "text": text}], **extra}
        return call(adapter, server, build_request(spec))

    obj = {"type": "object", "properties": {"ok": {"type": "boolean"}},
           "required": ["ok"], "additionalProperties": False}
    found = {}
    r = run("hello", [{"role": "system", "text": "Answer in uppercase."}])
    found[c.SYSTEM_ROLE] = bool(r.text) and r.text == r.text.upper()
    r = run("good morning", tools=[{"name": "lookup", "schema": obj}], forced_tool="lookup")
    found[c.FORCED_TOOL] = r.tool_name == "lookup"
    r = run("report status", output_schema=obj, strict_schema=True)
    try:
        found[c.STRICT_SCHEMA] = set(json.loads(r.text)) == {"ok"}
    except (TypeError, ValueError):
        found[c.STRICT_SCHEMA] = False
    r = run("Repeat: one HALT two", stop=["HALT"])
    found[c.STOP] = r.text == "one " and r.finish_reason == "stop"
    r = run("Repeat: hi")
    found[c.USAGE] = r.input_tokens is not None and r.output_tokens is not None
    words = " ".join(["w"] * 80)
    r = run("Repeat: " + words)
    found[c.OUTPUT_LIMIT] = r.text is not None and len(r.text.split()) == 80
    filler = [{"role": "user", "text": " ".join(["pad"] * 10)} for _ in range(10)]
    r = run("First word?", [{"role": "user", "text": "zebra"}, *filler])
    found[c.CONTEXT] = r.text == "zebra"
    a = run("same question", temperature=1.0, seed=7)
    b = run("same question", temperature=1.0, seed=7)
    found[c.SEED] = a.text == b.text
    return found


def decide(required: set, verified: set, allow_degraded: bool = False) -> c.Decision:
    """Dispatch only if required is a subset of verified. Otherwise name what is missing."""
    missing = tuple(sorted(set(required) - set(verified)))
    if not missing:
        return c.Decision("dispatch")
    return c.Decision("degraded" if allow_degraded else "reject", missing)


def route(req, targets, matrix, allow_degraded: bool = False):
    """Pick a target for preferred-then-fallback order.

    targets: list of (adapter, server). matrix: {adapter.target: probe result}.
    Return (index, Decision) of the first target that can dispatch. If none can:
    with allow_degraded, the earliest target with the fewest missing capabilities,
    action "degraded"; else (None, Decision("reject", missing of the preferred target)).
    """
    need = required_capabilities(req)
    decisions = [decide(need, {k for k, ok in matrix[a.target].items() if ok}, allow_degraded)
                 for a, _ in targets]
    for i, d in enumerate(decisions):
        if d.action == "dispatch":
            return i, d
    if allow_degraded:
        i = min(range(len(decisions)), key=lambda k: len(decisions[k].missing))
        return i, decisions[i]
    return None, decisions[0]


def field_statuses(req, effective: c.EffectiveRequest, verified: dict) -> dict:
    """Per-field status of the canonical request against the effective bytes.

    Fields reported, only when the request uses them: "system", "forced_tool",
    "strict_schema", "stop", "max_output_tokens", "temperature", "seed".
    Read effective.body (not the adapter's promises). Status, first rule that applies:
      "emulated"    the capability is listed in effective.emulations
      "dropped"     the meaning is nowhere in the body
      "weakened"    the body carries less than asked (e.g. auto tool choice, another
                    limit, strict false), or `verified` shows the target ignores it
      "transformed" the meaning was moved into another field's content
      "renamed"     same value under a different wire key
      "preserved"   same value under the same name
    Canonical names are the list above. temperature has no capability.
    """
    body = json.loads(effective.body)
    alpha = effective.target == "alpha"
    system = "\n".join(m.text for m in req.messages if m.role == "system")
    out = {}

    def status(name, cap, value, expected, key):
        if cap in effective.emulations:
            out[name] = "emulated"
        elif value is None:
            out[name] = "dropped"
        elif value != expected or (cap and not verified.get(cap, False)):
            out[name] = "weakened"
        else:
            out[name] = "preserved" if key == name else "renamed"

    if system:
        if alpha:
            status("system", c.SYSTEM_ROLE, body.get("system"), system, "system")
        else:
            in_human = any(system in t["body"] for t in body["turns"] if t["speaker"] == "human")
            as_sys = any(t["speaker"] == "sys" for t in body["turns"])
            if in_human:
                out["system"] = "transformed" if verified.get(c.SYSTEM_ROLE) else "weakened"
            else:
                out["system"] = "weakened" if as_sys else "dropped"
    if req.forced_tool:
        key = "function_call" if alpha else "tool_mode"
        v = body.get(key)
        if isinstance(v, dict):
            v = v.get("name", v.get("force"))
        status("forced_tool", c.FORCED_TOOL, v, req.forced_tool, key)
    if req.strict_schema:
        key = "response_schema" if alpha else "format"
        fmt = body.get(key) or {}
        sent = fmt.get("schema", fmt.get("json_schema"))
        value = None if "strict" not in fmt else (fmt["strict"], sent)
        status("strict_schema", c.STRICT_SCHEMA, value, (True, req.output_schema), key)
    if req.stop:
        key = "stop_sequences" if alpha else "halt"
        status("stop", c.STOP, body.get(key), list(req.stop), key)
    key = "max_output_tokens" if alpha else "limit"
    status("max_output_tokens", c.OUTPUT_LIMIT, body.get(key), req.max_output_tokens, key)
    key = "temperature" if alpha else "heat"
    status("temperature", None, body.get(key), req.temperature, key)
    if req.seed is not None:
        status("seed", c.SEED, body.get("seed"), req.seed, "seed")
    return out
