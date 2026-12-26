"""Reference MCP client."""
from __future__ import annotations

import itertools

from cache import ToolListCache
from wire import LIST_CHANGED, METHOD_NOT_FOUND, MODERN, UNSUPPORTED_VERSION, StreamDropped, request


class ToolProtocolError(Exception):
    pass


class EffectUnknown(Exception):
    pass


class Client:
    def __init__(self, transport, clock, versions=(MODERN,), legacy_ok=True, era_cache=None, write_tools=()):
        self.transport, self.clock = transport, clock
        self.versions, self.legacy_ok = list(versions), legacy_ok
        self.era_cache = {} if era_cache is None else era_cache
        self.write_tools = set(write_tools)
        self.cache = ToolListCache(clock)
        self._ids = itertools.count(1)
        self._version = {}

    def _send(self, method, params=None, auth="anon", version="era", on_notify=None):
        if version == "era":
            origin = self.transport.origin
            version = None if self.era_cache.get(origin) == "legacy" else self._version.get(origin, self.versions[0])
        return self.transport.send(request(next(self._ids), method, params, version), auth, on_notify)

    def connect(self, auth="anon"):
        origin = self.transport.origin
        if origin in self.era_cache:
            return self.era_cache[origin]
        version = self.versions[0]
        response = self._send("server/discover", auth=auth, version=version)
        error = response.get("error")
        if error and error["code"] == UNSUPPORTED_VERSION:
            common = [v for v in self.versions if v in error.get("data", {}).get("supported", [])]
            if not common:
                return "incompatible"
            version = common[0]
            response = self._send("server/discover", auth=auth, version=version)
            error = response.get("error")
        if error:
            if error["code"] != METHOD_NOT_FOUND or not self.legacy_ok:
                return "incompatible"
            if "error" in self._send("initialize", auth=auth, version=None):
                return "incompatible"
            self.era_cache[origin] = "legacy"
        else:
            self.era_cache[origin] = "modern"
            self._version[origin] = version
        return self.era_cache[origin]

    def _result(self, response):
        if "error" in response:
            raise ToolProtocolError(response["error"])
        return response["result"]

    def list_tools(self, auth="anon"):
        origin = self.transport.origin
        cached = self.cache.get(origin, auth)
        if cached is not None:
            return cached
        r = self._result(self._send("tools/list", auth=auth))
        self.cache.put(origin, auth, r["tools"], r.get("ttlMs", 0), r.get("cacheScope", "private"))
        return r["tools"]

    def subscribe(self, auth="anon"):
        def on_notify(note):
            if note["method"] == LIST_CHANGED:
                self.cache.invalidate(self.transport.origin)
        self._result(self._send("subscriptions/listen", {"toolsListChanged": True}, auth, on_notify=on_notify))

    def call_tool(self, name, arguments, auth="anon", verify=None):
        params = {"name": name, "arguments": arguments}
        try:
            return self._result(self._send("tools/call", params, auth))
        except StreamDropped:
            if name in self.write_tools and "idempotency_key" not in arguments:
                if verify is None:
                    raise EffectUnknown(name)
                if verify():
                    return {"resultType": "complete", "verified": True}
            return self._result(self._send("tools/call", params, auth))
