"""BREAK: starter/bugged_ledger.py has one real bug. This passes once it is gone."""
import bugged_ledger as bugged

HINT = ("HINT: log C and R after every call, and note how many calls are in flight. "
        "What should R be when nothing is in flight?")


def test_small_action_fits_after_large_ones_were_refused():
    led = bugged.BudgetLedger({"model_calls": 6, "tool_attempts": 8, "cost_uusd": 250_000})
    done = 0
    for _ in range(5):
        led.admit({"model_calls": 1, "cost_uusd": 300_000})       # never fits
        a = led.admit({"model_calls": 1, "cost_uusd": 30_000})
        if a.ok:
            led.reconcile(a.id, {"model_calls": 1, "cost_uusd": 20_000})
            done += 1
    assert done == 5, f"only {done} of 5 affordable calls were admitted; C={led.committed}. {HINT}"


def test_order_of_resources_does_not_matter():
    for keys in (("model_calls", "cost_uusd"), ("cost_uusd", "model_calls")):
        led = bugged.BudgetLedger({"model_calls": 2, "cost_uusd": 100})
        q = {"model_calls": 1, "cost_uusd": 500}
        assert led.admit({k: q[k] for k in keys}).failing == ("cost_uusd",), HINT
        assert led.reserved == {"model_calls": 0, "cost_uusd": 0}, f"R={led.reserved}. {HINT}"
