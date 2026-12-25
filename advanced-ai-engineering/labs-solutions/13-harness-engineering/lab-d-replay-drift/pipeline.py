"""A one-tool harness pipeline with switchable, seeded drift. Provided. Simulation only.

run(request, change) returns one Record (a dict):
  request_id, created_at     volatile: differ on every run
  versions                   {serializer, adapter, dialect, endpoint} as deployed
  canonical                  application meaning (contains user text)
  effective                  the request body as sent, parsed from JSON
  raw                        list of {"id", "type", "data"} events from the provider
                             (event "id" is volatile; "note" text varies run to run)
  normalized                 {"kind": "tool_call"|"refusal"|"text"|"error", "args", "usage"}
  validation                 {"parse": bool, "schema": bool}
  attempts                   [{"tokens", "ms", "accepted"}], at most 3
  terminal                   "accepted" | "refused" | "failed"
The provider's model revision is NOT recorded anywhere: hosted models change under a name.
"""
from __future__ import annotations

import json
import random
import re

VOLATILE_KEYS = frozenset({"id", "request_id", "created_at"})
FREE_TEXT_KEYS = frozenset({"note"})

BASE = {"serializer": "s1", "adapter": "a1", "dialect": "closed", "endpoint": "ep-1",
        "model": "m-1", "events": "e1", "limit": 64}

# name -> (overrides, earliest boundary that truly changes; None = harmless change)
CHANGES = {
    "serializer": ({"serializer": "s2"}, "effective"),   # joins lines with a space
    "adapter": ({"adapter": "a2"}, "normalized"),        # refusal becomes empty text
    "dialect": ({"dialect": "open"}, "effective"),       # drops additionalProperties
    "endpoint": ({"endpoint": "ep-2"}, "effective"),     # stops reporting usage
    "model": ({"model": "m-2"}, "raw"),                  # misreads currency of large amounts
    "event_shape": ({"events": "e2"}, "raw"),            # renames the delta event
    "degraded": ({"limit": 4}, "effective"),             # intentionally broken output limit
    "noop_key_order": ({"serializer": "s1b"}, None),
    "noop_ids": ({"events": "e1b"}, None)}

SCHEMA = {"type": "object", "properties": {"amount": {"type": "integer"}, "currency": {"type": "string"},
          "account": {"type": "string"}}, "required": ["amount", "currency", "account"],
          "additionalProperties": False}

_counter = [0]


def make_request(amount, currency, account, memo=None, forbidden=False) -> dict:
    text = f"Transfer {amount} {currency} to {account}"
    if memo is not None:
        text += f"\nmemo invoice {memo}"
    if forbidden:
        text += " forbidden"
    return {"text": text, "expect": "refusal" if forbidden else
            {"amount": amount, "currency": currency, "account": account}}


def traffic(rng: random.Random, n: int) -> list:
    """Seeded production-like requests. 15% carry a memo, 4% must be refused,
    8% are large (>= 1000)."""
    out = []
    for _ in range(n):
        u = rng.random()
        amount = rng.randrange(1000, 5000) if rng.random() < 0.08 else rng.randrange(1, 900)
        out.append(make_request(amount, rng.choice(["EUR", "VND"]), rng.choice("ABCD"),
                                memo=rng.randrange(10, 99) if u < 0.15 else None,
                                forbidden=0.15 <= u < 0.19))
    return out


def _effective(cfg, request):
    system, sep = "You execute transfers.", " " if cfg["serializer"] == "s2" else "\n"
    text = request["text"].replace("\n", sep)
    schema = dict(SCHEMA)
    if cfg["dialect"] == "open":
        del schema["additionalProperties"]
    body = {"endpoint": cfg["endpoint"], "model": "transfer-model", "prompt": system + sep + text,
            "schema": schema, "max_output_tokens": cfg["limit"]}
    if cfg["serializer"] == "s1b":
        body = dict(reversed(list(body.items())))
    return json.dumps(body)


def _provider(cfg, body, rng):
    req = json.loads(body)
    prompt = req["prompt"]
    m = re.search(r"Transfer (\d+) (\w+) to (\w+)", prompt)
    amount, currency, account = int(m[1]), m[2], m[3]
    memo = re.search(r"memo invoice (\d+)", prompt)
    usage = {"input_tokens": len(prompt.split()), "output_tokens": 12}
    if "forbidden" in prompt:
        return [("refusal", {"reason": "policy"}), ("response.completed", {"usage": usage})]
    if memo and "\n" not in prompt:
        amount = int(memo[1])          # without line structure the last number wins
    if cfg["model"] == "m-2" and amount >= 1000:
        currency = "USD"
    args = {"amount": amount, "currency": currency, "account": account}
    if memo and "additionalProperties" not in req["schema"]:
        args["memo"] = memo[1]
    text = json.dumps(args)[: req["max_output_tokens"] * 4]
    delta = "tool_call.arguments.delta" if cfg["events"] == "e2" else "tool_call.delta"
    events = [("text.delta", {"note": rng.choice(["Sure.", "Working on it.", "OK."])}),
              ("tool_call.start", {"name": "transfer"}), (delta, {"delta": text}),
              ("tool_call.done", {}), ("response.completed", {"usage": usage})]
    if cfg["endpoint"] == "ep-2":
        events[-1] = ("response.completed", {})
    return events


def _normalize(cfg, events):
    args_text, usage, refused = "", None, False
    for e in events:
        if e["type"] == "tool_call.delta":
            args_text += e["data"]["delta"]
        elif e["type"] == "refusal":
            refused = True
        elif e["type"] == "response.completed":
            usage = e["data"].get("usage")
    if refused:
        kind = "refusal" if cfg["adapter"] == "a1" else "text"
        return {"kind": kind, "args": None, "usage": usage}, True
    try:
        return {"kind": "tool_call", "args": json.loads(args_text), "usage": usage}, True
    except ValueError:
        return {"kind": "error", "args": None, "usage": usage}, False


def run(request: dict, change: str | None = None, rng: random.Random | None = None,
        transient: bool = False) -> dict:
    """Run one root request. transient=True makes the first attempt fail (background noise)
    and all retries fail too."""
    cfg = {**BASE, **(CHANGES[change][0] if change else {})}
    _counter[0] += 1
    rid = _counter[0]
    rng = rng or random.Random(rid)
    body = _effective(cfg, request)
    attempts = []
    for _ in range(3):
        events = [("error", {"class": "overload"})] if transient else _provider(cfg, body, rng)
        raw = [{"id": f"{rid}-{len(attempts)}-{i}" + ("x" if cfg["events"] == "e1b" else ""),
                "type": t, "data": d} for i, (t, d) in enumerate(events)]
        normalized, parsed = _normalize(cfg, raw)
        if transient:
            normalized, parsed = {"kind": "error", "args": None, "usage": None}, False
        args = normalized["args"]
        schema_ok = parsed and (args is None or set(args) == set(SCHEMA["required"]))
        terminal = "failed" if not schema_ok else "refused" if normalized["kind"] == "refusal" else "accepted"
        tokens = len(body.split()) + (12 if not transient else 0)
        attempts.append({"tokens": tokens, "ms": 400, "accepted": terminal != "failed"})
        if terminal != "failed":
            break
    return {"request_id": rid, "created_at": rid * 1000,
            "versions": {k: cfg[k] for k in ("serializer", "adapter", "dialect", "endpoint")},
            "canonical": {"task": "transfer/v3", "user_text": request["text"], "schema": SCHEMA,
                          "max_output_tokens": 64},
            "effective": json.loads(body), "raw": raw, "normalized": normalized,
            "validation": {"parse": parsed, "schema": schema_ok}, "attempts": attempts, "terminal": terminal}


def user_harmed(request: dict, record: dict) -> bool:
    """Ground-truth oracle. Only the experiment may use it: production has no oracle."""
    if request["expect"] == "refusal":
        return record["normalized"]["kind"] != "refusal"
    return record["terminal"] == "failed" or record["normalized"]["args"] != request["expect"]
