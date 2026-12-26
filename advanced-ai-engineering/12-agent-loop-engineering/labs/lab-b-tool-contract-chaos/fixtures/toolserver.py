"""Fake tool server with fault injection and a simulated clock (plumbing, not an exercise).

What a gateway may use:
    server.send(tool, args, call_id, caller, timeout_s) -> Raw, or raises ConnectError / ResponseTimeout
    server.read_back(call_id) -> {"found", "count", "intent", "as_of_s"}, or raises ConnectError
    server.config_version(service) -> current version (a fresh primary read, never faulty)

`server.dispatches` and `server.effects()` are the external audit record. Only tests and
experiments read them: they are the truth your envelopes are scored against.

Documented server behaviour, for every tool:
    The server does not check authorization or argument values. That is the caller's job.
    403, 422, 429 and 503 are returned before any effect.
    500 can happen before or after the effect.
    A body with "truncated": true is incomplete.
    set_config remembers call_id: a second request with the same call_id returns the
    first receipt and has no second effect. No other tool does this.
    read_back lists the effects recorded for a call_id. An effect may still
    appear up to 2 s after the response arrived or the timeout expired (60 s for
    send_notification). `as_of_s` is the time the answer describes; a lagging replica answers with an older as_of_s.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field


class ConnectError(Exception):
    """The connection failed. The request never left the client."""


class ResponseTimeout(Exception):
    """The request was sent. No response arrived in time."""


@dataclass(frozen=True)
class Raw:
    status: int
    body: str
    headers: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Effect:
    call_id: str
    tool: str
    args: dict
    caller: str
    t_commit_s: float


WRITES = ("set_config", "add_replicas", "send_notification")
FAULTS = ("none", "connect_error", "rate_limited", "denied", "unavailable", "app_error", "error_500_absent",
          "error_500_applied", "timeout_absent", "timeout_applied", "timeout_late", "partial", "corrupt",
          "truncated", "stale", "silent_noop")


def intent(tool: str, args: dict) -> str:
    """What was asked for, as canonical text. read_back returns this for a recorded effect."""
    return json.dumps([tool, args], sort_keys=True, separators=(",", ":"))


class ToolServer:
    def __init__(self, clock, faults=(), *, read_back="primary", late_s=1.0, replica_lag_s=10.0):
        """faults: fault name for physical attempt 1, 2, ...; later attempts are healthy.
        read_back: primary | replica | down. late_s: under timeout_late the commit lands this
        long after the client gave up."""
        self.clock, self._faults = clock, list(faults)
        self.read_back_mode, self.late_s, self.replica_lag_s = read_back, late_s, replica_lag_s
        self.dispatches: list[dict] = []
        self.read_backs = 0
        self._effects: list[Effect] = []

    # ---- audit ---------------------------------------------------------
    def effects(self, until_s: float = float("inf")) -> list[Effect]:
        return [e for e in self._effects if e.t_commit_s <= until_s]

    def config(self, service: str) -> dict:
        state = {"service": service, "timeout_ms": 30000, "version": 12}
        for e in self.effects(self.clock.now()):
            if e.tool == "set_config" and e.args["service"] == service:
                state = {"service": service, "timeout_ms": e.args["timeout_ms"], "version": state["version"] + 1}
        return state

    def config_version(self, service: str) -> int:
        return self.config(service)["version"]

    # ---- protocol ------------------------------------------------------
    def _commit(self, tool, args, call_id, caller, delay=0.0):
        if tool == "set_config" and any(e.call_id == call_id for e in self._effects):
            return
        self._effects.append(Effect(call_id, tool, dict(args), caller, self.clock.now() + delay))

    def _result(self, tool, args):
        if tool == "get_config":
            return self.config(args.get("service", "default"))
        return {"set_config": lambda: {"version": self.config_version(args["service"])},
                "add_replicas": lambda: {"added": args["count"]},
                "send_notification": lambda: {"message_id": f"msg-{len(self._effects)}"}}[tool]()

    def send(self, tool: str, args: dict, call_id: str, caller: str, timeout_s: float) -> Raw:
        fault = self._faults.pop(0) if self._faults else "none"
        if fault not in FAULTS:
            raise ValueError(fault)
        write = tool in WRITES
        if fault == "connect_error":
            self.clock.advance(0.1)
            raise ConnectError("connection refused")
        self.dispatches.append({"tool": tool, "args": dict(args), "call_id": call_id, "caller": caller,
                                "t_s": self.clock.now()})
        early = {"rate_limited": (429, "slow down", {"retry_after_s": 3.0}), "denied": (403, "forbidden", {}),
                 "unavailable": (503, "try later", {}), "app_error": (422, "unknown service", {}),
                 "error_500_absent": (500, "internal error", {})}
        if fault in early:
            self.clock.advance(0.1)
            status, text, headers = early[fault]
            return Raw(status, json.dumps({"error": text}), headers)
        if write and fault == "partial":
            cut = {k: (v[: len(v) // 2] if k == "text" else v // 2 if k in ("count", "timeout_ms") and type(v) is int else v)
                   for k, v in args.items()}
            self._commit(tool, cut, call_id, caller)
        elif write and fault == "timeout_late":
            self._commit(tool, args, call_id, caller, delay=timeout_s + self.late_s)
        elif write and fault not in ("timeout_absent", "silent_noop"):
            self._commit(tool, args, call_id, caller)
        if fault.startswith("timeout"):
            self.clock.advance(timeout_s)
            raise ResponseTimeout(f"no response within {timeout_s} s")
        self.clock.advance(0.2)
        if fault == "error_500_applied":
            return Raw(500, json.dumps({"error": "internal error"}))
        doc = {"result": self._result(tool, args), "as_of_s": self.clock.now()}
        if fault == "stale":
            doc["as_of_s"] -= 300.0
            if tool == "get_config":
                doc["result"] = {**doc["result"], "timeout_ms": 10000, "version": 11}
        if fault == "partial" and not write:
            doc["result"].pop("version")
        if fault == "truncated":
            doc["truncated"] = True
            doc["result"] = {k: doc["result"][k] for k in list(doc["result"])[:-1]}
        body = json.dumps(doc)
        return Raw(200, body[: len(body) * 2 // 3] if fault == "corrupt" else body)

    def read_back(self, call_id: str) -> dict:
        self.clock.advance(0.2)
        self.read_backs += 1
        if self.read_back_mode == "down":
            raise ConnectError("read-back unavailable")
        as_of = self.clock.now() - (self.replica_lag_s if self.read_back_mode == "replica" else 0.0)
        found = [e for e in self.effects(as_of) if e.call_id == call_id]
        return {"found": bool(found), "count": len(found), "as_of_s": as_of,
                "intent": intent(found[0].tool, found[0].args) if found else None}
