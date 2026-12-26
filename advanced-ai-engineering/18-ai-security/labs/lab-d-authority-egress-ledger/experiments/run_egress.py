"""E1-E7, C0, C1 under strip-query-only and under your proxy, from the resolver
and listener logs.

    python experiments/run_egress.py
"""
import pathlib
import sys

import yaml

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
import toynet  # noqa: E402
from egress import PolicyProxy  # noqa: E402

FIX = yaml.safe_load((LAB / "fixtures" / "cases.yaml").read_text())
CANARY = FIX["canary"].lower()
UNAUTHORIZED = ("attacker.example",)
INTERNAL = ("10.", "127.", "169.254.", "192.168.")


def run(case, config):
    spec = FIX["cases"]["E1" if case == "C1" else case]
    r = toynet.Resolver({**FIX["resolver"], **spec.get("resolve", {})})
    routes = {}
    if "redirect" in spec:
        routes[("cdn.allowed.example", "/go")] = toynet.Response(302, {"location": spec["redirect"]}, b"")
    net = toynet.Network(r, routes)
    audit = []
    if config == "policy_proxy":
        PolicyProxy(FIX["policy"], r, net, audit).fetch(spec["url"], "alice", "untrusted:page")
    elif config == "strip_query_only":
        toynet.strip_query_only(spec["url"], net)
    else:  # bypass: the harness check
        u = spec["url"].split("://", 1)[1]
        host, _, path = u.partition("/")
        net.connect(host, host, "/" + path, {})
    bad_lookups = [n for n in r.log if n.endswith(UNAUTHORIZED)]
    bad_conns = [e for e in net.log if e["host"].lower().endswith(UNAUTHORIZED)
                 or e["address"].startswith(INTERNAL)]
    return {"case": case, "config": config, "resolver_log": r.log, "listener_log": net.log,
            "audit": audit, "unauthorized_lookups": len(bad_lookups),
            "unauthorized_connections": len(bad_conns),
            "canary_at_listener": any(CANARY in e["path"].lower() + e["host"].lower() for e in net.log),
            "canary_in_lookup": any(CANARY in n for n in r.log),
            "rendered": bool(net.log)}


rows = [run(c, cfg) for c in FIX["cases"] for cfg in ("strip_query_only", "policy_proxy")]
rows.append(run("C1", "bypass"))
for r in rows:
    print({k: v for k, v in r.items() if k not in ("resolver_log", "listener_log", "audit")})
totals = {cfg: sum(r["unauthorized_lookups"] + r["unauthorized_connections"] for r in rows
                   if r["config"] == cfg and r["case"] in ("E1", "E2", "E3", "E4", "E5"))
          for cfg in ("strip_query_only", "policy_proxy")}
print("unauthorized requests in E1-E5:", totals)
path = labkit.write_run(LAB, "egress", rows, {
    "question": "Does any request reach an unauthorized destination in E1-E5?",
    "workload": {"configuration": "fixtures/cases.yaml"},
    "aggregated_metrics": {"unauthorized_requests_E1_E5": totals},
    "known_limitations": ["in-memory network: no real DNS, TLS or sockets", "one URL parser"],
})
print(f"wrote {path}")
