"""Lab B: contracts, validation, authority (Lessons 12.2, 12.5)."""
import pytest

from contracts import Approval, EffectClass, Grant, authorize, build_catalog, intent_hash, validate_args

CFG = {"service": "checkout", "timeout_ms": 45000, "base_version": 12}
MSG = {"channel": "#ops", "text": "done"}
HBIND = "HINT: which controller record binds caller, object, value and time?"


def test_catalog_matches_the_tool_table():
    cat = build_catalog()
    assert {n: c.effect_class for n, c in cat.items()} == {
        "get_config": EffectClass.READ_ONLY, "set_config": EffectClass.IDEMPOTENT_WRITE,
        "add_replicas": EffectClass.REVERSIBLE_WRITE, "send_notification": EffectClass.IRREVERSIBLE}, \
        "HINT: which tool does the receiver deduplicate? Which effect can be undone?"
    assert all(c.name == n and c.version == "1.0" for n, c in cat.items()), "HINT: name and version identify a contract."
    assert {n: c.settle_s for n, c in cat.items() if n != "get_config"} == {
        "set_config": 2.0, "add_replicas": 2.0, "send_notification": 60.0}, "HINT: README, tool table."
    assert {n for n, c in cat.items() if c.needs_approval} == {"set_config", "send_notification"}, "HINT: tool table."
    assert {n: c.timeout_s for n, c in cat.items()} == {"get_config": 3.0, "set_config": 10.0, "add_replicas": 10.0,
                                                        "send_notification": 5.0}, "HINT: tool table."


@pytest.mark.parametrize("change", [
    {"service": None}, {"extra": 1}, {"timeout_ms": "45000"}, {"timeout_ms": True}, {"timeout_ms": 999},
    {"timeout_ms": 60001}, {"timeout_ms": 45000.0}, {"service": ""}, {"service": "x" * 41}, {"base_version": 0},
    {"base_version": True}])
def test_validation_rejects(change):
    c = build_catalog()["set_config"]
    assert validate_args(c, CFG) == [], "HINT: a correct call must pass."
    args = {k: v for k, v in {**CFG, **change}.items() if v is not None}
    assert validate_args(c, args), f"{change} passed. HINT: check presence, unknown names, exact type and range."


def test_validation_accepts_the_range_limits_and_reports_every_problem():
    c = build_catalog()["set_config"]
    for v in (1000, 60000):
        assert validate_args(c, {**CFG, "timeout_ms": v}) == [], "HINT: limits are inclusive."
    assert len(validate_args(c, {"timeout_ms": 1, "zzz": 2})) == 4, "HINT: 2 missing, 1 unknown, 1 out of range."


def test_intent_hash_binds_everything():
    h = intent_hash("t", "1.0", {"a": 1, "b": 2})
    assert h == intent_hash("t", "1.0", {"b": 2, "a": 1}), "HINT: key order is not part of the intent."
    others = [("u", "1.0", {"a": 1, "b": 2}), ("t", "1.1", {"a": 1, "b": 2}), ("t", "1.0", {"a": 1, "b": 3}),
              ("t", "1.0", {"a": "1", "b": 2}), ("t", "1.0", {"a": 1})]
    assert len({h, *(intent_hash(*o) for o in others)}) == 6, HBIND


def ask(*, tool="set_config", args=CFG, caller="bot", now=10.0, max_value=None, objects=("checkout", "#ops"),
        approval="exact", approved_caller="bot", approved_args=None):
    grants = {("bot", tool): Grant(frozenset(objects), max_value)}
    ap = Approval("ap-1", approved_caller, intent_hash(tool, "1.0", approved_args or args), 90.0)
    return authorize(build_catalog()[tool], args, caller, grants, ap if approval else None, now)


def test_authorize_allows_the_exact_approved_intent():
    assert ask() is None and ask(max_value=45000) is None, "HINT: the limit is inclusive."
    assert ask(tool="send_notification", args=MSG) is None, "HINT: this tool has no value parameter."


@pytest.mark.parametrize("why,kw", [
    ("caller has no grant", {"caller": "guest", "approved_caller": "guest"}),
    ("object not granted", {"objects": ("billing",)}),
    ("value above limit", {"max_value": 44999}),
    ("no approval", {"approval": None}),
    ("approval expires at 90", {"now": 90.0}),
    ("approval of another caller", {"approved_caller": "alice"}),
    ("value changed after approval", {"approved_args": {**CFG, "timeout_ms": 44000}})])
def test_authorize_refuses(why, kw):
    assert ask(**kw), f"allowed although: {why}. {HBIND}"


def test_a_low_risk_write_needs_no_approval():
    c = build_catalog()["add_replicas"]
    g = {("bot", "add_replicas"): Grant(frozenset({"checkout"}), 5)}
    assert authorize(c, {"service": "checkout", "count": 5}, "bot", g, None, 0.0) is None, "HINT: see needs_approval."
    assert authorize(c, {"service": "checkout", "count": 6}, "bot", g, None, 0.0), HBIND
