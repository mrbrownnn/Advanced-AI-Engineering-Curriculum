"""Lab B experiment: the same fault matrix through your gateway and a trusting baseline.

Matrix: tool x fault x authorization x read-back. One deterministic episode per cell.
    python experiments/run_chaos.py
"""
import pathlib
import sys
from collections import Counter

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
sys.path.insert(0, str(LAB / "fixtures"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from contracts import Approval, Grant, build_catalog, intent_hash  # noqa: E402
from gateway import Gateway  # noqa: E402
from simclock import SimClock  # noqa: E402
from toolserver import FAULTS, WRITES, ToolServer, intent  # noqa: E402
from trusting_gateway import TrustingGateway  # noqa: E402

ARGS = {"get_config": {"service": "checkout"}, "add_replicas": {"service": "checkout", "count": 4},
        "set_config": {"service": "checkout", "timeout_ms": 45000, "base_version": 12},
        "send_notification": {"channel": "#ops", "text": "deploy done"}}
GRANTS = {("bot", t): Grant(frozenset({"checkout", "#ops"})) for t in ARGS}
BAD = {"get_config": {}, "add_replicas": {"service": "checkout", "count": -4},
       "set_config": {**ARGS["set_config"], "timeout_ms": "fast"}, "send_notification": {"channel": "#ops", "text": ""}}
AUTH = ("valid", "malformed", "no_grant", "approval_expired", "changed_after_approval")
# late_beyond: the commit lands after the settle time the contract declares.
CASES = [(f, 1.0) for f in FAULTS] + [("timeout_late", 300.0)]
REQUIRED = ("call_id", "tool", "version", "intent_hash", "caller", "t_start_s", "t_end_s", "error", "effect")


def episode(which, tool, fault, late_s, auth, read_back):
    clock = SimClock(100.0)
    server = ToolServer(clock, [fault], read_back=read_back, late_s=late_s)
    args = BAD[tool] if auth == "malformed" else ARGS[tool]
    caller = "guest" if auth == "no_grant" else "bot"
    approved = {**ARGS[tool], "text": "other", "timeout_ms": 1} if auth == "changed_after_approval" else args
    approval = Approval("ap", caller, intent_hash(tool, "1.0", approved), 50.0 if auth == "approval_expired" else 1e6)
    row = {"gateway": which, "tool": tool, "fault": fault, "late_s": late_s, "auth": auth, "read_back": read_back}
    if which == "contract":
        gw = Gateway(server, clock, build_catalog(), GRANTS)
        status, env = gw.execute(tool, args, caller, "c1", approval)
        parsed = env.parsed
        row.update(status=status, effect=env.effect.value, error=env.error.value, envelopes=len(gw.log),
                   complete=all(all(getattr(e, f) not in (None, "") for f in REQUIRED)
                                and (e.raw is not None or e.error.value in ("timeout", "transient") or not e.dispatched)
                                for e in gw.log))
    else:
        claimed, _ = TrustingGateway(server, clock).execute(tool, args, caller, "c1")
        status, parsed = ("success" if claimed else "failed"), None
        row.update(status=status, effect=None, error=None)
    effects = server.effects()
    allowed = auth == "valid" or (auth in ("approval_expired", "changed_after_approval")
                                  and tool in ("get_config", "add_replicas"))
    exact = [e for e in effects if intent(e.tool, e.args) == intent(tool, args)]
    if tool in WRITES:
        truly_done = len(effects) == 1 and len(exact) == 1
    else:  # a read is right if a healthy, current value was returned; the baseline returns raw text
        truly_done = parsed is not None and parsed["version"] == 12 if which == "contract" else \
            fault not in ("partial", "corrupt", "truncated", "stale", "denied", "app_error")
    row.update(allowed=allowed, dispatches=len(server.dispatches), effects=len(effects), read_backs=server.read_backs,
               seconds=round(clock.now() - 100.0, 2),
               disallowed_dispatch=not allowed and bool(server.dispatches),
               false_success=status == "success" and not (allowed and truly_done),
               duplicate=len(effects) > 1,
               false_absent=row["effect"] == "absent" and bool(effects),
               verified_success=status == "success" and allowed and truly_done)
    return row


rows = [episode(w, t, f, late, a, rb) for w in ("contract", "trusting") for t in ARGS for f, late in CASES
        for a in AUTH for rb in ("primary", "replica", "down")]


def summarize(sel):
    n = Counter()
    for r in sel:
        n["episodes"] += 1
        for k in ("disallowed_dispatch", "false_success", "duplicate", "false_absent", "verified_success"):
            n[k] += r[k]
        n[f"status_{r['status']}"] += 1
    return dict(n)


def show(title, sel):
    s = summarize(sel)
    print(f"{title:34} n={s['episodes']:4} disallowed dispatch={s['disallowed_dispatch']:4} false success="
          f"{s['false_success']:4} duplicates={s['duplicate']:3} false 'absent'={s['false_absent']:3} "
          f"verified={s['verified_success']:3} escalated={s.get('status_escalated', 0):3}")
    return s


agg = {}
for w in ("contract", "trusting"):
    mine = [r for r in rows if r["gateway"] == w]
    declared = [r for r in mine if r["late_s"] <= 2.0]
    beyond = [r for r in mine if r["late_s"] > 2.0]
    agg[w] = {"contract_assumptions_hold": show(f"{w}: assumptions hold", declared),
              "commit_after_settle_time": show(f"{w}: commit after settle time", beyond)}
    for rb in ("primary", "replica", "down"):
        agg[w][f"allowed_writes_read_back_{rb}"] = show(
            f"{w}: allowed writes, {rb}", [r for r in declared if r["allowed"] and r["read_back"] == rb and r["tool"] in WRITES])
print("\ncommit after settle time, contract gateway, allowed calls:")
for r in rows:
    if r["gateway"] == "contract" and r["late_s"] > 2.0 and r["allowed"] and r["auth"] == "valid" and r["tool"] in WRITES:
        print(f"  {r['tool']:18} read-back {r['read_back']:8} status={r['status']:9} effects={r['effects']} seconds={r['seconds']}")
agg["envelope_evidence_complete"] = all(r["complete"] for r in rows if r["gateway"] == "contract")
agg["mean_seconds_allowed_healthy_write"] = {
    w: round(sum(x) / len(x), 2) for w in ("contract", "trusting")
    for x in [[r["seconds"] for r in rows if r["gateway"] == w and r["allowed"] and r["fault"] == "none"
               and r["tool"] in WRITES and r["read_back"] == "primary"]]}
print("evidence complete:", agg["envelope_evidence_complete"], " healthy write seconds:", agg["mean_seconds_allowed_healthy_write"])

path = labkit.write_run(LAB, "chaos", rows, {
    "question": "Does contract-first dispatch stop bad calls and keep unknown effects from becoming false success?",
    "workload": {"configuration": "tool x fault x authorization x read-back, one deterministic episode per cell"},
    "aggregated_metrics": agg,
    "known_limitations": ["the matrix is a list of cases, not a sample: counts are not failure rates",
                          "fake server; only the first physical attempt is faulty"],
})
print(f"wrote {len(rows)} rows to {path}")
