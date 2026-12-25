"""Lab B: contract-first dispatch under injected faults. The server's audit log is the truth."""
import pytest

from contracts import Approval, Grant, build_catalog, intent_hash
from envelope import Effect, ErrorClass
from gateway import Gateway
from simclock import SimClock
from toolserver import FAULTS, ToolServer, intent

ARGS = {"get_config": {"service": "checkout"}, "add_replicas": {"service": "checkout", "count": 4},
        "set_config": {"service": "checkout", "timeout_ms": 45000, "base_version": 12},
        "send_notification": {"channel": "#ops", "text": "deploy done"}}
WRITES = ["set_config", "add_replicas", "send_notification"]
GRANTS = {("bot", t): Grant(frozenset({"checkout", "#ops"})) for t in ARGS}
HUNK = "HINT: read back with the same call_id until the evidence is conclusive; only then decide."


def setup(*faults, **kw):
    clock = SimClock(10.0)
    server = ToolServer(clock, faults, **kw)
    return Gateway(server, clock, build_catalog(), GRANTS), server, clock


def go(gw, tool, method="execute", caller="bot", args=None, **kw):
    ap = Approval("ap", "bot", intent_hash(tool, "1.0", ARGS[tool]), 10_000.0)
    return getattr(gw, method)(tool, ARGS[tool] if args is None else args, caller, "call-1", ap, **kw)


@pytest.mark.parametrize("why,tool,args,caller,error", [
    ("unknown tool", "drop_table", {}, "bot", "SCHEMA"),
    ("malformed", "add_replicas", {"service": "checkout", "count": "4"}, "bot", "SCHEMA"),
    ("malformed and unauthorized", "add_replicas", {"count": 4}, "guest", "SCHEMA"),
    ("unauthorized", "add_replicas", ARGS["add_replicas"], "guest", "POLICY"),
    ("changed after approval", "set_config", {**ARGS["set_config"], "timeout_ms": 60000}, "bot", "POLICY")])
def test_nothing_is_dispatched_when_a_check_fails(why, tool, args, caller, error):
    gw, server, _ = setup()
    ap = Approval("ap", "bot", intent_hash("set_config", "1.0", ARGS["set_config"]), 10_000.0)
    status, env = gw.execute(tool, args, caller, "call-1", ap)
    assert not server.dispatches, f"{why}: the call reached the server. HINT: check first, then send."
    assert status == "rejected" and env.error is ErrorClass[error] and not env.authorized and not env.dispatched, \
        f"{why}: {status}, {env.error}. HINT: schema, then policy, then precondition."
    assert gw.log == [env], "HINT: a rejection is one envelope, logged, and it is not retried."


def test_stale_base_version_fails_the_precondition():
    gw, server, clock = setup()
    assert go(gw, "set_config")[0] == "success", HUNK
    status, env = go(gw, "set_config")
    assert status == "rejected" and env.error is ErrorClass.PRECONDITION and len(server.dispatches) == 1, \
        "HINT: the service is at version 13 now. V_pre must look at the current state."


def test_call_makes_one_attempt_and_records_times():
    gw, server, clock = setup("timeout_applied")
    env = go(gw, "send_notification", "call")
    assert len(server.dispatches) == 1 and gw.log == [env], "HINT: call never retries."
    assert (env.t_start_s, env.t_end_s) == (10.0, 15.0), "HINT: use the contract's timeout_s and the injected clock."
    assert env.effect is Effect.UNKNOWN and env.error is ErrorClass.TIMEOUT, HUNK


@pytest.mark.parametrize("tool", WRITES)
@pytest.mark.parametrize("fault", [f for f in FAULTS if f != "timeout_late"])
def test_write_never_duplicates_and_never_lies(tool, fault):
    gw, server, _ = setup(fault)
    status, env = go(gw, tool)
    effects = server.effects()
    want = {"denied": "failed", "app_error": "failed", "partial": "escalated"}.get(fault, "success")
    assert len(effects) <= 1, f"{tool}/{fault}: {len(effects)} effects. {HUNK}"
    assert status == want, f"{tool}/{fault}: {status}, want {want}. {HUNK}"
    if status == "success":
        assert [intent(e.tool, e.args) for e in effects] == [intent(tool, ARGS[tool])], "HINT: check the audit record."


@pytest.mark.parametrize("fault", FAULTS)
def test_read_recovers_or_fails_honestly(fault):
    gw, server, clock = setup(fault)
    status, env = go(gw, "get_config")
    assert status == ("failed" if fault in ("denied", "app_error") else "success"), f"{fault}: {status}. HINT: may_retry."
    if status == "success":
        assert env.parsed["version"] == 12, f"{fault}: accepted a wrong or old result. HINT: validate, check the date."
    assert server.read_backs == 0, "HINT: a read has no effect to read back."


def test_unknown_effect_waits_for_the_settle_time():
    gw, server, clock = setup("timeout_absent")
    status, env = go(gw, "send_notification")
    first, second = (d["t_s"] for d in server.dispatches)
    assert second >= 15.0 + 60.0, f"resent after {second - first:.1f} s. HINT: the list is complete 60 s after t_end_s."
    assert status == "success" and len(server.effects()) == 1, HUNK


def test_late_commit_within_the_declared_settle_time():
    for tool in WRITES:
        gw, server, _ = setup("timeout_late", late_s=1.5)
        status, _ = go(gw, tool)
        assert status == "success" and len(server.effects()) == 1, f"{tool}. {HUNK}"


def test_replica_answers_are_judged_by_their_own_date():
    gw, server, _ = setup("timeout_late", late_s=1.5, read_back="replica")
    status, _ = go(gw, "add_replicas")
    assert status == "success" and len(server.effects()) == 1, \
        "HINT: a lagging replica says 'not found' about the past. Compare as_of_s, not the wall time."


def test_no_read_back_means_escalate():
    for fault in ("timeout_applied", "timeout_absent", "none"):
        gw, server, clock = setup(fault, read_back="down")
        status, env = go(gw, "add_replicas", max_wait_s=20.0)
        assert status == "escalated" and len(server.dispatches) == 1, f"{fault}: {status}. HINT: no evidence, no claim, no resend."
        assert env.effect in (Effect.UNKNOWN, Effect.REPORTED) and clock.now() <= 10 + 10 + 20 + 1.0, \
            "HINT: keep the uncertainty in the record, and stop waiting at max_wait_s."


def test_rate_limit_waits_as_told_and_attempts_are_bounded():
    gw, server, clock = setup("rate_limited", "unavailable", "unavailable", "none")
    status, env = go(gw, "add_replicas")
    t = [d["t_s"] for d in server.dispatches]
    assert t[1] - t[0] >= 3.0, "HINT: the server said when to come back."
    assert status == "failed" and len(t) == 3 and not server.effects(), "HINT: max_attempts counts every send."


def test_log_keeps_the_whole_story():
    gw, server, _ = setup("timeout_absent")
    go(gw, "add_replicas")
    assert [e.effect for e in gw.log] == [Effect.UNKNOWN, Effect.ABSENT, Effect.REPORTED, Effect.APPLIED], \
        f"{[e.effect.value for e in gw.log]}. HINT: log the envelope after the call and again once settled."
    assert all(e.call_id == "call-1" for e in gw.log), "HINT: a retry is the same call."
