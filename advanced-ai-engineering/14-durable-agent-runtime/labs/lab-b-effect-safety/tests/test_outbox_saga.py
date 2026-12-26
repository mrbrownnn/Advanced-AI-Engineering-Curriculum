import pytest
from outbox import Consumer, outbox_lag, place_order, relay
from saga import StepSpec, run_saga
from services import ActionService
from sim import Broker, Crash, History, Injector, TxStore

ORDER = [StepSpec("reserve", compensation="release"), StepSpec("charge", compensation="refund"),
         StepSpec("confirm_email", correction="cancel_email"), StepSpec("ship")]


def apply(tx, payload):
    if "amount" not in payload:
        tx.put("shipped", "garbage", 1)
        raise ValueError("poison")
    tx.put("total", "sum", (tx.get("total", "sum") or 0) + payload["amount"])


def pipeline(*crash_at):
    inj = Injector(*crash_at)
    store, broker = TxStore(inj), Broker(inj)
    consumer = Consumer(store, apply)
    messages = {"o1": {"amount": 5}, "o2": {"bad": True}, "o3": {"amount": 7}}
    read, crashed = 0, 0
    while True:
        try:
            for order_id, payload in messages.items():
                place_order(store, order_id, payload)
            relay(store, broker)
            while read < len(broker.messages):
                if consumer.receive(broker.messages[read]) != "retry":
                    read += 1
            return store, broker, inj, consumer
        except Crash:
            crashed += 1
            assert crashed < 5


def test_outbox_to_inbox_without_crashes():
    store, broker, _, consumer = pipeline()
    assert store.get("total", "sum") == 12 and outbox_lag(store) == 0
    assert set(store.rows("dead")) == {"o2"}, "HINT: give up on poison after max_attempts and move on"
    assert not store.rows("shipped"), "HINT: a failed handler must leave no writes"
    assert consumer.receive(broker.messages[0]) == "duplicate"


def test_outbox_crash_at_every_boundary():
    for i, label in enumerate(pipeline()[2].trace):
        store = pipeline(i)[0]
        assert store.get("total", "sum") == 12, f"HINT: crash at {label} lost or doubled a message"
        assert set(store.rows("dead")) == {"o2"} and outbox_lag(store) == 0


def execute(script, *crash_at, steps=ORDER):
    inj = Injector(*crash_at)
    journal, service = History(inj=inj), ActionService(inj, **script)
    for _ in range(5):
        try:
            return run_saga("wf-42", steps, journal, service), service, journal, inj
        except Crash:
            continue
    raise AssertionError("did not finish")


SCRIPTS = {
    "happy": ({}, "completed", ["reserve", "charge", "confirm_email", "ship"], []),
    "ship_fails": ({"fail": ["ship"]}, "compensated",
                   ["reserve", "charge", "confirm_email", "cancel_email", "refund", "release"], []),
    "refund_fails": ({"fail": ["ship", "refund"]}, "partially_compensated",
                     ["reserve", "charge", "confirm_email", "cancel_email", "release"], ["refund"]),
    "both_fail": ({"fail": ["ship", "refund", "release"]}, "compensation_failed",
                  ["reserve", "charge", "confirm_email", "cancel_email"], ["refund", "release"]),
    "ship_reply_lost": ({"lose_reply": ["ship"]}, "completed",
                        ["reserve", "charge", "confirm_email", "ship"], []),
    "ship_request_dropped": ({"drop": ["ship"]}, "completed",
                             ["reserve", "charge", "confirm_email", "ship"], []),
    "ship_unknowable": ({"lose_reply": ["ship"], "query_down": ["ship"]}, "manual_recovery",
                        ["reserve", "charge", "confirm_email", "ship"], ["ship"]),
}


@pytest.mark.parametrize("name", SCRIPTS)
def test_saga_outcomes(name):
    script, state, applied, manual = SCRIPTS[name]
    result, service, _, _ = execute(script)
    assert (result.state, result.manual) == (state, manual), "HINT: see run_saga's state table"
    assert service.applied == applied, "HINT: reverse dependency order; never undo on an unknown outcome"
    if state in ("compensated", "partially_compensated", "compensation_failed"):
        assert result.irreversible == ["confirm_email"]


@pytest.mark.parametrize("name", [n for n in SCRIPTS if n not in ("ship_reply_lost", "ship_request_dropped",
                                                                   "ship_unknowable")])
def test_saga_crash_at_every_boundary(name):
    script, state, applied, manual = SCRIPTS[name]
    for i, label in enumerate(execute(script)[3].trace):
        result, service, journal, _ = execute(script, i)
        assert (result.state, result.manual, service.applied) == (state, manual, applied), (
            f"HINT: crash at {label} changed the outcome")
        keys = [e["key"] for e in journal.events if e["type"] == "IntentRecorded"]
        assert len(keys) == len(set(keys)), f"HINT: intent recorded twice after crash at {label}"


@pytest.mark.parametrize("name", ["ship_reply_lost", "ship_request_dropped"])
def test_saga_unknown_outcomes_under_crashes(name):
    script, state, applied, manual = SCRIPTS[name]
    for i, label in enumerate(execute(dict(script))[3].trace):
        result, service, _, _ = execute(dict(script), i)
        assert (result.state, service.applied) == (state, applied), f"HINT: crash at {label}"


def test_compensation_is_registered_before_the_effect():
    journal, service = History(), ActionService()
    real = service.execute

    def checked(key, action):
        intents = {e["key"]: e for e in journal.events if e["type"] == "IntentRecorded"}
        assert key in intents, "HINT: once the effect exists it is too late to remember it"
        spec = next(s for s in ORDER if s.action == action)
        assert intents[key]["compensation"] == (spec.compensation or spec.correction)
        return real(key, action)

    service.execute = checked
    run_saga("wf-42", ORDER, journal, service)
