import pytest

from client import Client, EffectUnknown, ToolProtocolError
from server import MockServer
from wire import LIST_CHANGED, MODERN, PV_KEY, UNSUPPORTED_VERSION, SimClock, Transport, make_tools, request

URL = "https://tools.example"


def setup(mode="modern", client_kw=None, **server_kw):
    clock = SimClock()
    server = MockServer(URL, make_tools(5), mode=mode, **server_kw)
    transport = Transport(server, clock)
    client = Client(transport, clock, write_tools={"tool_00"}, **(client_kw or {}))
    return clock, server, transport, client


def names(tools):
    return [t["name"] for t in tools]


def count(transport, method):
    return sum(m["method"] == method for m in transport.log)


def test_discover_and_version_error():
    _, server, *_ = setup()
    r = server.handle(request(1, "server/discover"))["result"]
    assert r["supportedVersions"] == [MODERN] and r["resultType"] == "complete", "HINT: see step 2 of Lesson 38.2."
    assert r["capabilities"]["tools"]["listChanged"] is True and r["instructions"]
    for version in ("2099-01-01", "2020-01-01", None):
        e = server.handle(request(2, "tools/list", version=version))["error"]
        assert e["code"] == UNSUPPORTED_VERSION and e["data"]["supported"] == [MODERN], \
            "HINT: membership in an enumerated list, and tell the client what you do support."


@pytest.mark.parametrize("method", ["ping", "logging/setLevel", "initialize"])
def test_removed_methods(method):
    _, server, *_ = setup()
    assert "error" in server.handle(request(1, method)), "HINT: 2026-07-28 removed this method."


@pytest.mark.parametrize("mode,legacy_ok,era", [("modern", True, "modern"), ("legacy", True, "legacy"),
                                                ("dual", True, "modern"), ("legacy", False, "incompatible")])
def test_eras(mode, legacy_ok, era):
    *_, client = setup(mode, client_kw={"legacy_ok": legacy_ok})
    assert client.connect() == era, "HINT: what does the server answer to discover?"
    if era != "incompatible":
        assert names(client.list_tools()) == names(make_tools(5)), "HINT: legacy requests carry no _meta."


@pytest.mark.parametrize("mode,works", [("modern", False), ("dual", True), ("legacy", True)])
def test_legacy_client(mode, works):
    _, server, *_ = setup(mode)
    hello = server.handle(request(1, "initialize", version=None))
    listing = server.handle(request(2, "tools/list", version=None))
    assert ("result" in hello and "result" in listing) == works, "HINT: legacy clients cannot fall forward."


def test_legacy_needs_handshake():
    _, server, *_ = setup("legacy")
    assert "error" in server.handle(request(1, "tools/list", version=None)), "HINT: handshake first."


def test_era_cached_per_origin():
    clock, _, transport, client = setup()
    client.connect()
    n = len(transport.log)
    client.connect()
    again = Client(transport, clock, era_cache=client.era_cache)
    assert again.connect() == "modern" and len(transport.log) == n, "HINT: the era cache is keyed by origin."


def test_version_negotiation():
    *_, transport, client = setup(client_kw={"versions": ("2027-03-01", MODERN)})
    assert client.connect() == "modern", "HINT: read data.supported."
    client.list_tools()
    assert transport.log[-1]["params"]["_meta"][PV_KEY] == MODERN, "HINT: remember the version you agreed on."


@pytest.mark.parametrize("server_version", ["2027-05-01", "2024-01-01"])
def test_no_common_version(server_version):
    *_, transport, client = setup(supported=[server_version])
    assert client.connect() == "incompatible", "HINT: a newer or older date string is not compatibility."
    assert count(transport, "server/discover") == 1, "HINT: with nothing in common there is nothing to retry."


def test_list_order_and_authorization():
    everything = {f"tool_{i:02d}" for i in range(5)}
    _, server, *_ = setup(visible=lambda auth: {"tool_01", "tool_02"} if auth == "low" else everything)

    def listing(auth, rid):
        return names(server.handle(request(rid, "tools/list"), auth)["result"]["tools"])

    assert listing("high", 1) == listing("high", 2), "HINT: same caller, same order."
    assert listing("low", 3) == ["tool_01", "tool_02"], "HINT: the list may vary by authorization."
    hidden = server.handle(request(4, "tools/call", {"name": "tool_03", "arguments": {}}), "low")
    assert "error" in hidden, "HINT: a tool you cannot see is unknown to you."
    shuffled = MockServer(URL, make_tools(8), shuffle_seed=3)
    orders = {tuple(names(shuffled.handle(request(i, "tools/list"))["result"]["tools"])) for i in range(6)}
    assert len(orders) > 1, "HINT: shuffle_seed reshuffles on every request."


def test_notifications_only_to_subscribers():
    _, server, *_ = setup()
    heard, deaf = [], []
    server.handle(request(1, "subscriptions/listen", {"toolsListChanged": True}), notify=heard.append)
    server.handle(request(2, "subscriptions/listen", {"toolsListChanged": False}), notify=deaf.append)
    server.set_tools(make_tools(2))
    assert [n["method"] for n in heard] == [LIST_CHANGED] and deaf == [], "HINT: opt-in only."


def test_cache_ttl_scope_and_subscription():
    clock, server, transport, client = setup(ttl_ms=60_000, cache_scope="private")
    client.connect()
    client.list_tools("alice")
    client.list_tools("alice")
    assert count(transport, "tools/list") == 1, "HINT: a fresh entry is served from cache."
    client.list_tools("bob")
    assert count(transport, "tools/list") == 2, "HINT: a private list is never shared across contexts."
    clock.advance_to(60)
    client.list_tools("alice")
    assert count(transport, "tools/list") == 3, "HINT: age equal to the TTL is expired."
    client.subscribe("alice")
    server.set_tools(make_tools(2))
    clock.advance_to(61)
    assert len(client.list_tools("alice")) == 2, "HINT: a change notification invalidates the entry."


def test_public_scope_and_zero_ttl():
    *_, transport, client = setup(ttl_ms=60_000, cache_scope="public")
    client.connect()
    client.list_tools("alice")
    client.list_tools("bob")
    assert count(transport, "tools/list") == 1, "HINT: public entries are shared."
    *_, transport, client = setup(ttl_ms=0)
    client.connect()
    client.list_tools()
    client.list_tools()
    assert count(transport, "tools/list") == 2, "HINT: ttlMs 0 is never fresh."


def test_unknown_tool_is_protocol_error():
    *_, client = setup()
    client.connect()
    with pytest.raises(ToolProtocolError):
        client.call_tool("nope", {})


def dropped(args, verify=None, name="tool_00"):
    _, server, transport, client = setup()
    client.connect()
    transport.drop_next = 1
    out = client.call_tool(name, args, verify=verify(server) if verify else None)
    calls = [m for m in transport.log if m["method"] == "tools/call"]
    return server, calls, out


def test_reissue_with_idempotency_key():
    server, calls, _ = dropped({"idempotency_key": "k"})
    assert len(calls) == 2 and len(server.effects) == 1, "HINT: the server deduplicates on the key."
    assert calls[0]["id"] != calls[1]["id"], "HINT: a re-issue is a new request."


def test_reissue_with_verification():
    server, calls, out = dropped({}, verify=lambda s: (lambda: len(s.effects) > 0))
    assert len(calls) == 1 and len(server.effects) == 1 and out["verified"], "HINT: check the postcondition first."
    _, calls, _ = dropped({}, verify=lambda s: (lambda: False))
    assert len(calls) == 2, "HINT: if the effect did not happen, send it again."


def test_unknown_effect_is_not_retried():
    _, server, transport, client = setup()
    client.connect()
    transport.drop_next = 1
    with pytest.raises(EffectUnknown):
        client.call_tool("tool_00", {})
    assert len(server.effects) == 1 and count(transport, "tools/call") == 1, \
        "HINT: a blind retry of a write duplicates it."


def test_read_only_is_reissued():
    _, calls, _ = dropped({}, name="tool_01")
    assert len(calls) == 2, "HINT: reading twice has no effect."
