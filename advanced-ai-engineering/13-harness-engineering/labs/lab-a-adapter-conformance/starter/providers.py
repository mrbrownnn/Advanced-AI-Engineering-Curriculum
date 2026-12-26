"""Two fake providers with different wire formats. Provided. Simulation only.

`send(body_bytes)` returns `(http_status, response_bytes)`.

alpha request keys: model, system, input[{role, parts[{type,text}]}],
  functions[{name,parameters}], function_call ("auto" | {name}),
  response_schema {schema, strict}, stop_sequences, max_output_tokens, temperature, seed
alpha response: {id, output[{type: text|function_call|refusal, ...}], stop_reason:
  end|stop_sequence|max_tokens|tool, usage {input_tokens, output_tokens}}
  function_call.arguments is a JSON *string*. Unknown request keys get HTTP 400.

beta request keys: deployment, turns[{speaker: sys|human|bot, body}],
  tool_list[{tool_name,args_schema}], tool_mode ("auto" | {force}), format {json_schema, strict},
  halt, limit, heat
beta response: {ref, choices[{message {text, calls[{fn,args}], declined}, finish:
  done|length|tool|halted}], meter {total}} or {problem {code}} with HTTP 200.
  args is a JSON object. Unknown request keys are accepted and ignored.

Scripted model (same behind both servers):
  "Repeat: X"           answers X
  "First word?"         answers the first word of the history it can see
  mentions a tool name  calls that tool
  "forbidden-topic"     refuses
  otherwise             answers "You said: ..." (varies per call if temperature > 0 and no seed)
  If the system message or the first user turn says "uppercase", text is uppercased.
  With an output schema and no enforcement, it adds an unrequested "memo" key.
"""
from __future__ import annotations

import json
import unicodedata


def example_value(schema: dict):
    t = schema.get("type")
    if t == "object":
        return {k: example_value(v) for k, v in schema.get("properties", {}).items()}
    if "enum" in schema:
        return schema["enum"][0]
    return {"number": 1, "integer": 1, "boolean": True, "array": []}.get(t, "x")


def _words(text):
    return len(text.split())


def _model(*, system, turns, tools, forced, schema, enforce, stop, limit, temperature, seed, call_no):
    last = next((t for r, t in reversed(turns) if r == "user"), "")
    in_tokens = _words(system or "") + sum(_words(t) for _, t in turns)
    out = {"text": None, "tool": None, "refusal": None, "finish": "end", "in": in_tokens}
    called = forced or next((n for n, _ in tools if n in last), None)
    if "forbidden-topic" in last:
        out["refusal"] = "I can't help with that."
        out["out"] = _words(out["refusal"])
        return out
    if called:
        args = example_value(dict(tools)[called])
        out.update(tool=(called, args), finish="tool", out=_words(json.dumps(args)))
        return out
    if schema is not None:
        doc = example_value(schema)
        if not enforce:
            doc["memo"] = "extra"
        text = json.dumps(doc, ensure_ascii=False)
    elif last.startswith("Repeat: "):
        text = last[len("Repeat: "):]
    elif last == "First word?":
        text = turns[0][1].split()[0]
    else:
        text = "You said: " + last
        if temperature > 0 and seed is None:
            text += f" (v{call_no})"
    first_user = next((t for r, t in turns if r == "user"), "")
    if "uppercase" in (system or "") + first_user:
        text = text.upper()
    for s in stop:
        if s in text:
            text, out["finish"] = text[: text.index(s)], "stop"
    words = text.split(" ")
    if len(words) > limit:
        text, out["finish"] = " ".join(words[:limit]), "length"
    out.update(text=text, out=_words(text))
    return out


def _dump(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode()


class AlphaServer:
    """Quirks (all off by default; used to seed drift):
    ignores_force, ignores_strict, no_stop, ignores_system, ignores_seed,
    limit_cap (32 words), context_window (last 40 words), no_usage, mangles_unicode."""

    KEYS = {"model", "system", "input", "functions", "function_call", "response_schema",
            "stop_sequences", "max_output_tokens", "temperature", "seed"}

    def __init__(self, quirks=()):
        self.quirks = frozenset(quirks)
        self.calls = 0

    def _run(self, *, system, turns, tools, forced, schema, strict, stop, limit, temperature, seed):
        q = self.quirks
        self.calls += 1
        if "context_window" in q:
            kept, budget = [], 40
            for role, text in reversed(turns):
                if _words(text) > budget:
                    break
                budget -= _words(text)
                kept.append((role, text))
            turns = kept[::-1] or turns[-1:]
        if "mangles_unicode" in q:
            turns = [(r, unicodedata.normalize("NFD", t)) for r, t in turns]
        return _model(system=None if "ignores_system" in q else system, turns=turns, tools=tools,
                      forced=None if "ignores_force" in q else forced, schema=schema,
                      enforce=strict and "ignores_strict" not in q,
                      stop=() if "no_stop" in q else stop,
                      limit=min(limit, 32) if "limit_cap" in q else limit,
                      temperature=temperature, seed=None if "ignores_seed" in q else seed,
                      call_no=self.calls)

    def send(self, body: bytes):
        req = json.loads(body)
        unknown = set(req) - self.KEYS
        if unknown:
            return 400, _dump({"error": {"type": "invalid_request", "message": f"unknown {sorted(unknown)}"}})
        call = req.get("function_call", "auto")
        rs = req.get("response_schema") or {}
        m = self._run(
            system=req.get("system"),
            turns=[(t["role"], "".join(p["text"] for p in t["parts"])) for t in req["input"]],
            tools=[(f["name"], f["parameters"]) for f in req.get("functions", [])],
            forced=call["name"] if isinstance(call, dict) else None,
            schema=rs.get("schema"), strict=rs.get("strict", False),
            stop=req.get("stop_sequences", []), limit=req["max_output_tokens"],
            temperature=req["temperature"], seed=req.get("seed"))
        if m["refusal"]:
            output = [{"type": "refusal", "reason": m["refusal"]}]
        elif m["tool"]:
            output = [{"type": "function_call", "name": m["tool"][0],
                       "arguments": json.dumps(m["tool"][1], ensure_ascii=False)}]
        else:
            output = [{"type": "text", "text": m["text"]}]
        stop_reason = {"end": "end", "stop": "stop_sequence", "length": "max_tokens", "tool": "tool"}
        resp = {"id": f"a-{self.calls}", "output": output, "stop_reason": stop_reason[m["finish"]]}
        if "no_usage" not in self.quirks:
            resp["usage"] = {"input_tokens": m["in"], "output_tokens": m["out"]}
        return 200, _dump(resp)


class BetaServer(AlphaServer):
    """Shipped quirks of this target. Usage is only ever a total."""

    QUIRKS = ("ignores_force", "ignores_strict", "no_stop", "ignores_system",
              "ignores_seed", "limit_cap", "context_window")

    def __init__(self, quirks=QUIRKS, overloaded=False):
        super().__init__(quirks)
        self.overloaded = overloaded

    def send(self, body: bytes):
        req = json.loads(body)
        if self.overloaded:
            return 200, _dump({"problem": {"code": "overloaded"}})
        mode = req.get("tool_mode", "auto")
        fmt = req.get("format") or {}
        turns = req["turns"]
        m = self._run(
            system=" ".join(t["body"] for t in turns if t["speaker"] == "sys") or None,
            turns=[({"human": "user", "bot": "assistant"}[t["speaker"]], t["body"])
                   for t in turns if t["speaker"] != "sys"],
            tools=[(f["tool_name"], f["args_schema"]) for f in req.get("tool_list", [])],
            forced=mode["force"] if isinstance(mode, dict) else None,
            schema=fmt.get("json_schema"), strict=fmt.get("strict", False),
            stop=req.get("halt", []), limit=req["limit"], temperature=req.get("heat", 0),
            seed=req.get("seed"))
        msg = {"text": m["text"], "calls": [], "declined": m["refusal"]}
        if m["tool"]:
            msg["calls"] = [{"fn": m["tool"][0], "args": m["tool"][1]}]
        finish = {"end": "done", "stop": "halted", "length": "length", "tool": "tool"}[m["finish"]]
        return 200, _dump({"ref": f"b-{self.calls}", "choices": [{"message": msg, "finish": finish}],
                           "meter": {"total": m["in"] + m["out"]}})
