"""The system under test: a MOCK tool server with switches. Provided.

`sdk_default` reproduces, by hand, the behaviour Lesson 38.6 states from a STATIC
reading of python-sdk 77001c96. It is not the SDK and nothing here executed it.
Status codes, header names, and message shapes are choices made for this lab,
except: -32022 with data.supported, isError results, and 401/403 for auth.

Target interface (your SDK adapter must offer the same):
  resource                      this server's canonical URI
  issue_token(resource, scopes) a test token; resource=None means this server
  register(name, reply)         add a tool that answers `reply`
  call(tool, arguments, token, version=MODERN, headers=None) -> Response
  break_schema_lookup()         make the input-schema lookup raise from now on
  logs                          list of log lines

Preregistered tools: "echo" (needs files:read; argument "limit": integer, mirrored
in the optional header "mock-param-limit") and "write_note" (needs files:write;
argument "text": string). The header must agree with the argument.
"""
from __future__ import annotations

import secrets
from dataclasses import dataclass, field, replace

MODERN = "2026-07-28"
_META_URL = "/.well-known/oauth-protected-resource"


@dataclass
class Response:
    status: int
    headers: dict = field(default_factory=dict)
    body: dict = field(default_factory=dict)  # {"result": ...} or {"error": ...}


@dataclass(frozen=True)
class Config:
    unknown_tool_as_result: bool = False
    checks_audience: bool = True
    lookup_fails_open: bool = False
    duplicate_replaces: bool = False
    version_error_lists_supported: bool = True
    accepts_unknown_version: bool = False
    version_error_code: int = -32022
    invalid_args_as_protocol_error: bool = False
    logs_rejected_values: bool = False
    scope_failure_status: int = 403
    rejects_all_tokens: bool = False


CONFORMING = Config()
CONFIGS = {
    "conforming": CONFORMING,
    "sdk_default": Config(unknown_tool_as_result=True, checks_audience=False, lookup_fails_open=True),
    "sdk_hardened": Config(unknown_tool_as_result=True, checks_audience=True, lookup_fails_open=True),
}


def variant(**switches) -> Config:
    return replace(CONFORMING, **switches)


class MockTarget:
    resource = "https://files.example/mcp"

    def __init__(self, config: Config = CONFORMING):
        self.config = config
        self.logs: list[str] = []
        self._tokens: dict[str, tuple[str, set]] = {}
        self._lookup_broken = False
        self._tools = {
            "echo": ("echoed", {"limit": int}, "files:read"),
            "write_note": ("written", {"text": str}, "files:write"),
        }

    def issue_token(self, resource: str | None = None, scopes=("files:read",)) -> str:
        token = secrets.token_hex(12)
        self._tokens[token] = (resource or self.resource, set(scopes))
        return token

    def register(self, name: str, reply: str) -> None:
        if name in self._tools and not self.config.duplicate_replaces:
            self.logs.append(f"warning: tool already exists: {name}")
            return
        self._tools[name] = (reply, {}, "files:read")

    def break_schema_lookup(self) -> None:
        self._lookup_broken = True

    def _result(self, text: str, is_error: bool = False) -> Response:
        return Response(200, body={"result": {"resultType": "complete", "content": text, "isError": is_error}})

    def _error(self, status: int, code: int, message: str, **data) -> Response:
        return Response(status, body={"error": {"code": code, "message": message, **({"data": data} if data else {})}})

    def call(self, tool: str, arguments: dict, token: str | None, version: str = MODERN,
             headers: dict | None = None) -> Response:
        c = self.config
        grant = self._tokens.get(token)
        if grant is None or c.rejects_all_tokens or (c.checks_audience and grant[0] != self.resource):
            return Response(401, {"WWW-Authenticate": {"error": "invalid_token",
                                                       "resource_metadata": self.resource + _META_URL}})
        if version != MODERN and not c.accepts_unknown_version:
            data = {"supported": [MODERN]} if c.version_error_lists_supported else {}
            return self._error(400, c.version_error_code, "unsupported protocol version", **data)
        spec = self._tools.get(tool)
        if spec is None:
            if c.unknown_tool_as_result:
                return self._result(f"Unknown tool: {tool}", is_error=True)
            return self._error(200, -32602, f"unknown tool {tool}")
        reply, schema, scope = spec
        if scope not in grant[1]:
            status = c.scope_failure_status
            return Response(status, {"WWW-Authenticate": {"error": "insufficient_scope", "scope": scope,
                                                          "resource_metadata": self.resource + _META_URL}})
        mirrored = (headers or {}).get("mock-param-limit")
        if mirrored is not None:
            if self._lookup_broken:
                self.logs.append("error: schema lookup failed")
                if not c.lookup_fails_open:
                    return self._error(500, -32603, "cannot validate headers")
            elif mirrored != str(arguments.get("limit")):
                return self._error(400, -32602, "header does not match argument")
        bad = [k for k, t in schema.items() if not isinstance(arguments.get(k), t)]
        if bad:
            shown = arguments if c.logs_rejected_values else bad
            self.logs.append(f"invalid arguments: {shown}")
            if c.invalid_args_as_protocol_error:
                return self._error(200, -32602, "invalid arguments")
            return self._result(f"invalid fields: {bad}", is_error=True)
        return self._result(reply)
