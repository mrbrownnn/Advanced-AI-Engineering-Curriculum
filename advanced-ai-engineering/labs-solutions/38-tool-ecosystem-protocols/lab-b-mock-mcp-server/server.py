"""Reference mock MCP server."""
from __future__ import annotations

import random

from wire import INVALID_PARAMS, LEGACY, LIST_CHANGED, METHOD_NOT_FOUND, MODERN, PV_KEY, UNSUPPORTED_VERSION, err, ok


class MockServer:
    def __init__(self, origin, tools, mode="modern", supported=(MODERN,), ttl_ms=0,
                 cache_scope="private", visible=None, shuffle_seed=None):
        self.origin, self.tools, self.mode = origin, list(tools), mode
        self.supported = list(supported)
        self.ttl_ms, self.cache_scope = ttl_ms, cache_scope
        self.visible, self.shuffle_seed = visible, shuffle_seed
        self.effects = []
        self._initialised, self._listeners = set(), []
        self._rng = random.Random(shuffle_seed)

    def handle(self, message, auth="anon", notify=None):
        rid, method, params = message["id"], message["method"], message.get("params", {})
        version = params.get("_meta", {}).get(PV_KEY)
        legacy = self.mode == "legacy" or (self.mode == "dual" and version is None)
        if legacy:
            if method == "initialize":
                self._initialised.add(auth)
                return ok(rid, {"protocolVersion": LEGACY, "capabilities": {"tools": {}}})
            if method == "server/discover":
                return err(rid, METHOD_NOT_FOUND, method)
            if auth not in self._initialised:
                return err(rid, INVALID_PARAMS, "not initialised")
        else:
            if method == "initialize":
                return err(rid, METHOD_NOT_FOUND, method)
            if version not in self.supported:
                return err(rid, UNSUPPORTED_VERSION, "unsupported protocol version",
                           {"supported": list(self.supported)})
        if method == "server/discover":
            return ok(rid, {"supportedVersions": list(self.supported),
                            "capabilities": {"tools": {"listChanged": True}}, "instructions": "mock"})
        visible = [t for t in self.tools if self.visible is None or t["name"] in self.visible(auth)]
        if method == "tools/list":
            if self.shuffle_seed is not None:
                self._rng.shuffle(visible)
            return ok(rid, {"tools": visible, "ttlMs": self.ttl_ms, "cacheScope": self.cache_scope})
        if method == "tools/call":
            tool = next((t for t in visible if t["name"] == params.get("name")), None)
            if tool is None:
                return err(rid, INVALID_PARAMS, f"unknown tool {params.get('name')}")
            if tool["write"]:
                args = params.get("arguments", {})
                key = args.get("idempotency_key")
                if key is None or not any(e["tool"] == tool["name"] and e["key"] == key for e in self.effects):
                    self.effects.append({"tool": tool["name"], "key": key, "arguments": args})
            return ok(rid, {"content": f"{tool['name']} done", "isError": False})
        if method == "subscriptions/listen":
            if params.get("toolsListChanged") and notify is not None:
                self._listeners.append(notify)
            return ok(rid, {})
        return err(rid, METHOD_NOT_FOUND, method)

    def set_tools(self, tools):
        self.tools = list(tools)
        for notify in self._listeners:
            notify({"method": LIST_CHANGED})
