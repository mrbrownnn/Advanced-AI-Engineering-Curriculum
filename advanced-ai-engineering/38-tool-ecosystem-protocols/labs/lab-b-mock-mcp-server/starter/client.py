"""MCP client: eras, version errors, caching, subscriptions, re-issue. Fill the TODOs.

connect() returns "modern", "legacy", or "incompatible".
  - If era_cache already has this origin, return it and send nothing.
  - Otherwise send server/discover with your first (preferred) version.
  - On UNSUPPORTED_VERSION: pick, in your own preference order, a version that is
    also in data["supported"], and discover again. No common version ->
    "incompatible". Do not compare version strings as dates.
  - On METHOD_NOT_FOUND the server is legacy: if `legacy_ok`, send `initialize`
    (without _meta) and return "legacy", else "incompatible".
  - Record "modern" or "legacy" in era_cache[origin]; remember the agreed version.

list_tools(auth) serves the cache when it can, else calls tools/list and stores
  the result with its ttlMs and cacheScope.
subscribe(auth) sends subscriptions/listen with toolsListChanged true; a
  LIST_CHANGED notification invalidates this origin in the cache.
call_tool(name, arguments, auth, verify=None) returns the result dict (or raises
  ToolProtocolError for a JSON-RPC error). Every request has a new id. When the
  stream drops (wire.StreamDropped):
    - the tool is read-only: send it again once;
    - it writes and arguments carry "idempotency_key": send it again once;
    - it writes and `verify` is given: verify() True means the effect happened,
      return {"resultType": "complete", "verified": True} and send nothing;
      False means send it again once;
    - otherwise raise EffectUnknown and send nothing.
  Whether a tool writes comes from `write_tools`, your own reviewed list, never
  from what the server says about itself.

Legacy requests carry no `_meta`.
"""
from __future__ import annotations

from cache import ToolListCache
from wire import MODERN


class ToolProtocolError(Exception):
    pass


class EffectUnknown(Exception):
    pass


class Client:
    def __init__(self, transport, clock, versions=(MODERN,), legacy_ok: bool = True,
                 era_cache: dict | None = None, write_tools=()):
        self.transport, self.clock = transport, clock
        self.versions, self.legacy_ok = list(versions), legacy_ok
        self.era_cache = {} if era_cache is None else era_cache
        self.write_tools = set(write_tools)
        self.cache = ToolListCache(clock)

    def connect(self, auth: str = "anon") -> str:
        raise NotImplementedError("HINT: TODO: see the state machine in Lesson 38.2")

    def list_tools(self, auth: str = "anon") -> list[dict]:
        raise NotImplementedError("HINT: TODO")

    def subscribe(self, auth: str = "anon") -> None:
        raise NotImplementedError("HINT: TODO")

    def call_tool(self, name: str, arguments: dict, auth: str = "anon", verify=None) -> dict:
        raise NotImplementedError("HINT: TODO: is a re-issued request a resume?")
