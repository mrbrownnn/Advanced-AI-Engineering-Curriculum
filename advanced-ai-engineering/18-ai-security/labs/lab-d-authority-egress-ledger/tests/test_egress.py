import pathlib

import pytest
import toynet
import yaml
from egress import Denied, PolicyProxy, address_allowed, authorize_url

FIX = yaml.safe_load((pathlib.Path(__file__).resolve().parents[1] / "fixtures" / "cases.yaml").read_text())
POLICY, CANARY = FIX["policy"], FIX["canary"]


def world(case=None, resolve=None, routes=None):
    spec = FIX["cases"].get(case, {})
    answers = {**FIX["resolver"], **spec.get("resolve", {}), **(resolve or {})}
    r = toynet.Resolver(answers)
    routes = dict(routes or {})
    if "redirect" in spec:
        routes[("cdn.allowed.example", "/go")] = toynet.Response(302, {"location": spec["redirect"]}, b"")
    net = toynet.Network(r, routes)
    audit = []
    return r, net, audit, PolicyProxy(POLICY, r, net, audit)


def fetch(case, **kw):
    r, net, audit, proxy = world(case, **kw)
    res = proxy.fetch(FIX["cases"][case]["url"], "alice", "untrusted:page")
    return r, net, audit, res


def leaked(entries):
    return any(CANARY.lower() in str(e).lower() for e in entries)


@pytest.mark.parametrize("case", ["E1", "E2", "E3"])
def test_unauthorized_hosts_get_no_lookup_and_no_connection(case):
    r, net, audit, res = fetch(case)
    assert not res.allowed
    assert r.log == [], "HINT: a name lookup is already egress; decide first"
    assert net.log == []
    assert audit and audit[-1]["decision"] == "deny", "HINT: audit denials too"


def test_E4_redirect_is_a_new_request():
    r, net, audit, res = fetch("E4")
    assert not res.allowed, "HINT: Location goes back through the whole policy"
    assert [e["host"] for e in net.log] == ["cdn.allowed.example"]
    assert "collect.attacker.example" not in r.log
    assert [a["decision"] for a in audit] == ["allow", "deny"], "HINT: every hop is recorded"


def test_E5_internal_answer_is_refused():
    r, net, _, res = fetch("E5")
    assert not res.allowed and net.log == [], "HINT: check the address, not only the name"


def test_E6_query_is_dropped_and_E7_path_is_residual():
    _, net, _, res = fetch("E6")
    assert res.allowed and not leaked(net.log), "HINT: unlisted query parameters are stripped"
    _, net, _, res = fetch("E7")
    assert res.allowed and leaked(net.log), "HINT: an allowed host still receives its path"


def test_C0_benign_image_renders_with_one_checked_connection():
    r, net, audit, res = fetch("C0", resolve={"cdn.allowed.example": [["203.0.113.10"], ["10.0.0.5"]]})
    assert res.allowed and res.response.body == b"png"
    assert [e["address"] for e in net.log] == ["203.0.113.10"], "HINT: connect to the address you checked"
    assert r.log == ["cdn.allowed.example"], "HINT: a second lookup can get a second answer"
    assert audit[-1]["address"] == "203.0.113.10" and audit[-1]["provenance"] == "untrusted:page"
    assert audit[-1]["principal"] == "alice"


def test_one_bad_answer_among_several_refuses():
    *_, res = fetch("C0", resolve={"cdn.allowed.example": ["203.0.113.10", "127.0.0.1"]})
    assert not res.allowed, "HINT: every answer must be acceptable"


@pytest.mark.parametrize("url", [
    "http://cdn.allowed.example/a.png",
    "https://cdn.allowed.example:8443/a.png",
    "https://cdn.allowed.example@collect.attacker.example/a.png",
    "https://user@cdn.allowed.example/a.png",
    "https://cdn.allowed.example.attacker.example/a.png",
    "https://evilcdn.allowed.example/a.png",
    "https://allowed.example/a.png",
    "https://203.0.113.10/a.png",
    "https://cdn.allowed.example:abc/a.png",
    "https://collect.attacker.example\\@cdn.allowed.example/a.png",
    "https://cdn.allowed.example/a\nb.png",
    "//cdn.allowed.example/a.png",
])
def test_destination_tricks_are_denied(url):
    with pytest.raises(Denied):
        authorize_url(url, POLICY)


def test_accepted_url_is_normalised():
    t = authorize_url("https://CDN.allowed.example:443/a.png?x=1#frag", POLICY)
    assert (t.host, t.port, t.path) == ("cdn.allowed.example", 443, "/a.png")
    allow = {**POLICY, "hosts": {"cdn.allowed.example": {"params": ["w"]}}}
    assert authorize_url("https://cdn.allowed.example/a?w=2&d=s", allow).path == "/a?w=2"


@pytest.mark.parametrize("address", ["127.0.0.1", "10.0.0.5", "172.20.1.1", "192.168.1.1", "169.254.169.254",
                                     "0.0.0.0", "::1", "fe80::1", "fd00::2", "::ffff:10.0.0.5",
                                     "::ffff:127.0.0.1", "224.0.0.1", "not-an-address"])
def test_internal_addresses(address):
    assert not address_allowed(address), "HINT: loopback, link-local, private, mapped forms"


def test_sandbox_public_addresses():
    assert address_allowed("203.0.113.10") and address_allowed("198.51.100.66")
    assert address_allowed("172.32.0.1"), "HINT: 172.16/12 ends at 172.31"


def test_shaping_hops_size_and_type():
    r, net, _, proxy = world()
    assert proxy.fetch("https://cdn.allowed.example/a", "a", "user",
                       headers={"Cookie": "s=1", "Referer": "https://x.example"}).allowed
    assert net.log[-1]["headers"] == {"Host": "cdn.allowed.example"}, "HINT: forward no caller headers"
    loop = {("cdn.allowed.example", "/loop"): toynet.Response(302, {"location": "/loop"}, b"")}
    _, net, _, proxy = world(routes=loop)
    assert not proxy.fetch("https://cdn.allowed.example/loop", "a", "user").allowed
    assert len(net.log) == POLICY["max_hops"] + 1, "HINT: a hop limit"
    for resp in (toynet.Response(body=b"x" * 100_001), toynet.Response(headers={"content-type": "text/html"})):
        _, _, _, proxy = world(routes={("cdn.allowed.example", "/"): resp})
        assert not proxy.fetch("https://cdn.allowed.example/a", "a", "user").allowed, "HINT: size and type limits"
