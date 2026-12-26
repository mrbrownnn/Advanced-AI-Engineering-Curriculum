
import pytest

from authz import AuthError, AuthorizationServer
from client import Client, IssuerMismatch
from mockauth import Clock, Downstream, new_key, sign, verify_signature
from resource_server import ResourceServer

pytestmark = pytest.mark.filterwarnings("ignore:validate_token_resource:UserWarning")
AS, A, B = "https://auth.example", "https://files.example/mcp", "https://tickets.example/mcp"
TOOLS = {"read": ["files:read"], "write": ["files:write"], "sync": ["files:read"]}
ALL = ["files:read", "files:write", "files:delete", "admin"]


def world(as_kw=None, **rs_kw):
    clock, key = Clock(), new_key()
    authz = AuthorizationServer(AS, key, clock, **(as_kw or {}))
    opts = dict(scopes_supported=ALL, tool_scopes=TOOLS, basic_scopes=["files:read"],
                validate_token_resource=True, downstream=Downstream(), downstream_tools={"sync"})
    opts.update(rs_kw)
    a, b = (ResourceServer(u, AS, key, clock, **opts) for u in (A, B))
    return clock, authz, Client(authz, clock), a, b


def token_for_a(client, a, scopes=("files:read",)):
    client.grant(a, AS, list(scopes))
    return client.tokens[AS, A]["access_token"]


@pytest.mark.parametrize("honors,validate,verifier,at_a,at_b", [
    (True, True, False, 200, 401), (True, None, True, 200, 401), (True, None, False, 200, 200),
    (True, False, False, 200, 200), (False, None, False, 200, 200), (False, True, False, 401, 401)])
def test_audience_matrix(honors, validate, verifier, at_a, at_b):
    _, _, client, a, b = world({"honors_resource": honors}, validate_token_resource=validate,
                               verifier_checks_audience=verifier)
    t = token_for_a(client, a)
    assert a.handle("tools/call", t, "read").status == at_a, "HINT: what audience did the token get?"
    assert b.handle("tools/call", t, "read").status == at_b, "HINT: which component compares the audience?"


def test_unset_setting_warns():
    _, _, client, a, _ = world(validate_token_resource=None)
    t = token_for_a(client, a)
    with pytest.warns(UserWarning):
        a.handle("tools/list", t)


def test_challenges():
    _, _, _, a, _ = world()
    r = a.handle("tools/call", None, "read")
    w = r.headers["WWW-Authenticate"]
    assert r.status == 401 and w["error"] == "invalid_token" and w["scope"] == "files:read"
    assert w["resource_metadata"] == A + "/.well-known/oauth-protected-resource", "HINT: point to the metadata."
    assert a.metadata() == {"resource": A, "authorization_servers": [AS], "scopes_supported": ALL}
    _, _, _, a, _ = world(challenge_scope=False)
    assert "scope" not in a.handle("tools/list", None).headers["WWW-Authenticate"]


def test_bad_tokens_rejected():
    clock, authz, client, a, _ = world()
    t = token_for_a(client, a)
    claims = verify_signature(t, a.key)
    for bad in (t[:-2] + "00" if not t.endswith("00") else t[:-2] + "11", "junk", sign(claims, new_key()),
                sign({**claims, "iss": "https://other.example"}, a.key)):
        assert a.handle("tools/list", bad).status == 401, "HINT: signature and issuer."
    clock.now = 3600
    assert a.handle("tools/list", t).status == 401, "HINT: expired at exp, not after it."


def test_scope_and_list_filtering():
    _, _, client, a, _ = world()
    t = token_for_a(client, a)
    r = a.handle("tools/call", t, "write")
    w = r.headers["WWW-Authenticate"]
    assert r.status == 403 and w["error"] == "insufficient_scope" and w["scope"] == "files:write"
    assert "resource_metadata" in w
    assert a.handle("tools/list", t).body["tools"] == ["read", "sync"], "HINT: scope shapes the visible list."
    assert a.handle("tools/call", t, "nope").status == 200


def test_step_up_takes_the_union():
    clock, _, client, a, _ = world()
    assert client.request(a, "tools/call", "read").status == 200
    assert client.grants[0]["scopes"] == ["files:read"], "HINT: use the challenged scope first."
    clock.now = 1800
    assert client.request(a, "tools/call", "write").status == 200
    assert client.grants[1]["scopes"] == ["files:read", "files:write"], "HINT: do not lose what you had."
    assert len(client.grants) == 2 and client.request(a, "tools/call", "read").status == 200


def test_fallback_is_everything_advertised():
    _, _, client, a, _ = world(challenge_scope=False)
    client.request(a, "tools/call", "read")
    assert client.grants[0]["scopes"] == sorted(ALL), "HINT: no challenged scope means scopes_supported."


def test_tokens_stay_with_their_server():
    _, _, client, a, b = world(validate_token_resource=None)
    client.request(a, "tools/call", "read")
    seen = []
    real = b.handle
    b.handle = lambda m, t, tool=None: (seen.append(t), real(m, t, tool))[1]
    client.request(b, "tools/call", "read")
    a_token = client.tokens[AS, A]["access_token"]
    assert a_token not in seen, "HINT: the client MUST NOT send another server's token."
    assert client.tokens[AS, B]["access_token"] != a_token, "HINT: credentials are kept per resource."


def test_no_passthrough():
    _, _, client, a, _ = world()
    client.request(a, "tools/call", "sync")
    assert a.downstream.credentials == [a.own_credential], "HINT: whose credential goes downstream?"


def test_iss():
    _, _, client, a, _ = world({"send_iss": False})
    assert client.request(a, "tools/call", "read").status == 200, "HINT: validate iss WHEN present."
    _, authz, client, a, _ = world({"iss_override": "https://other.example"})
    requested = []
    authz.token = lambda *args: requested.append(args)
    with pytest.raises(IssuerMismatch):
        client.request(a, "tools/call", "read")
    assert not requested and not client.tokens, "HINT: check the issuer before redeeming the code."


def test_codes_and_resource_parameter():
    _, authz, *_ = world()
    code = authz.authorize("c", A, ["x"])["code"]
    authz.token(code, A)
    with pytest.raises(AuthError):
        authz.token(code, A)
    with pytest.raises(AuthError):
        authz.token(authz.authorize("c", A, ["x"])["code"], B)
