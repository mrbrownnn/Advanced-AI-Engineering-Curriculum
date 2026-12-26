"""Mock MCP server (Lessons 38.2 and 38.4). Fill the TODOs.

Contract of handle(message, auth, notify) -> response dict
(build responses with wire.ok / wire.err):

Eras
  mode "modern": every request needs params["_meta"][PV_KEY] in `supported`,
    otherwise error UNSUPPORTED_VERSION with data {"supported": [...]}. A request
    with no version at all (a legacy client) fails the same way. `initialize` is
    METHOD_NOT_FOUND.
  mode "legacy": only the handshake. `initialize` returns
    {"protocolVersion": LEGACY, "capabilities": {...}} and remembers `auth` as
    initialised. `server/discover` is METHOD_NOT_FOUND. Other requests from a
    caller that did not initialise are INVALID_PARAMS. `_meta` is ignored.
  mode "dual": a request with a version in `_meta` is handled as modern,
    one without as legacy.

Methods
  server/discover -> {"supportedVersions", "capabilities": {"tools": {"listChanged": True}},
                      "instructions"}
  tools/list      -> {"tools": [...], "ttlMs", "cacheScope"}; only tools in
                     visible(auth) if `visible` is set. The order is the same on
                     every request, unless shuffle_seed is set (the experiment's
                     "nondeterministic server"), then it is reshuffled per request.
  tools/call      params {"name", "arguments"}. An unknown or invisible tool is a
                  JSON-RPC error INVALID_PARAMS. A tool with "write": True appends
                  {"tool", "key", "arguments"} to self.effects. If arguments carry
                  an "idempotency_key" already seen for that tool, do not append
                  again. Success payload: {"content": "<tool name> done", "isError": False}.
  subscriptions/listen  params {"toolsListChanged": bool}; if true, keep `notify`.
  anything else   (including ping and logging/setLevel) -> METHOD_NOT_FOUND

set_tools(tools) replaces the tools and sends {"method": LIST_CHANGED} to every
kept notify callback.
"""
from __future__ import annotations

from wire import MODERN


class MockServer:
    def __init__(self, origin: str, tools: list[dict], mode: str = "modern", supported=(MODERN,),
                 ttl_ms: int = 0, cache_scope: str = "private", visible=None, shuffle_seed: int | None = None):
        self.origin, self.tools, self.mode = origin, list(tools), mode
        self.supported = list(supported)
        self.ttl_ms, self.cache_scope = ttl_ms, cache_scope
        self.visible, self.shuffle_seed = visible, shuffle_seed
        self.effects: list[dict] = []

    def handle(self, message: dict, auth: str = "anon", notify=None) -> dict:
        raise NotImplementedError("HINT: TODO: decide the era first, then the method")

    def set_tools(self, tools: list[dict]) -> None:
        raise NotImplementedError("HINT: TODO: who asked to hear about this?")
