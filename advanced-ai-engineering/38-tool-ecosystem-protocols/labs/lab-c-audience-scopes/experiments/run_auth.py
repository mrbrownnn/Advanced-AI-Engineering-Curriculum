"""Audience matrix, step-up exposure, challenge fallback, iss handling.

Everything here is a mock in one process. The accept/reject results follow from
the rules you implemented; they show your harness, not any real product.
    python experiments/run_auth.py
    LAB_IMPL=solution python experiments/run_auth.py
"""
import pathlib
import sys
import warnings

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

sys.path.insert(0, str(LAB / "fixtures"))
labkit.use_impl(LAB)
from authz import AuthorizationServer  # noqa: E402
from client import Client, IssuerMismatch  # noqa: E402
from exposure import all_tokens_exposure, current_token_exposure  # noqa: E402
from mockauth import Clock, new_key  # noqa: E402
from resource_server import ResourceServer  # noqa: E402

warnings.simplefilter("ignore", UserWarning)
AS = "https://auth.example"
A, B = "https://files.example/mcp", "https://tickets.example/mcp"


def world(honors=True, validate=None, verifier=False, scopes=("files:read", "files:write"), tools=None,
          basic=("files:read",), challenge=True, **as_kw):
    clock, key = Clock(), new_key()
    authz = AuthorizationServer(AS, key, clock, honors_resource=honors, **as_kw)
    tools = tools or {"read": ["files:read"], "write": ["files:write"]}
    servers = [ResourceServer(u, AS, key, clock, scopes, tools, basic, validate, verifier, challenge) for u in (A, B)]
    return clock, authz, Client(authz, clock), *servers


rows = []
for honors in (True, False):
    for validate, verifier in ((None, False), (True, False), (None, True)):
        a_ok = b_ok = 0
        for _ in range(100):
            clock, authz, client, a, b = world(honors, validate, verifier)
            client.grant(a, AS, ["files:read"])
            token = client.tokens[AS, A]["access_token"]
            a_ok += a.handle("tools/call", token, "read").status == 200
            b_ok += b.handle("tools/call", token, "read").status == 200
        rows.append({"test": "audience", "as_honors_resource": honors, "validate_token_resource": validate,
                     "verifier_checks_aud": verifier, "accepted_at_A": a_ok, "accepted_at_B": b_ok, "trials": 100})

four = ["files:read", "files:write", "files:delete", "admin"]
twelve = [f"s{i:02d}" for i in range(12)]
tasks = {
    "lesson (4 scopes, 1 then 2)": (four, {"t1": four[:1], "t2": four[1:2]}, four[:1]),
    "fixture (12 scopes, 2 then 4)": (twelve, {"t1": twelve[:2], "t2": twelve[2:4]}, twelve[:2]),
}
for name, (supported, tools, basic) in tasks.items():
    for policy, challenge, advertised, first in (("step-up", True, supported, basic),
                                                 ("all scopes, no challenge", False, supported, basic),
                                                 ("minimal scopes_supported, no challenge", False, basic, basic)):
        clock, authz, client, a, _ = world(True, True, scopes=advertised, tools=tools, basic=first,
                                           challenge=challenge)
        client.request(a, "tools/call", "t1")
        clock.now = 1800
        client.request(a, "tools/call", "t2")
        rows.append({"test": "exposure", "task": name, "policy": policy,
                     "first_grant": len(client.grants[0]["scopes"]), "grants": len(client.grants),
                     "current_token_scope_s": current_token_exposure(client.grants, 3600),
                     "all_tokens_scope_s": all_tokens_exposure(client.grants)})

for case, kw in (("present, correct", {}), ("absent", {"send_iss": False}),
                 ("wrong", {"iss_override": "https://other.example"})):
    clock, authz, client, a, _ = world(True, True, **kw)
    try:
        client.request(a, "tools/call", "read")
        outcome = "token obtained"
    except IssuerMismatch:
        outcome = "rejected"
    rows.append({"test": "iss", "case": case, "outcome": outcome, "tokens": len(client.tokens)})

for r in rows:
    print(r)
path = labkit.write_run(LAB, "auth", rows, {
    "question": "Which component rejects a token at the wrong server, and what does step-up save?",
    "workload": {"task": "second capability needed at 1800 s of 3600 s; token lifetime 3600 s"},
    "aggregated_metrics": {"rows": rows},
    "known_limitations": ["mock authorization and resource servers", "equal scope weights", "no revocation"],
})
print(f"wrote {len(rows)} rows to {path}")
