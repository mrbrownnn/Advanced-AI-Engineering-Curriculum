import pytest

import bugged_gateway
import recovery as rv
import wire


def check(args):
    return "ok"


@pytest.mark.parametrize("script,retry_after,deadline", [
    (["hang"], 1000, 10_000), (["rate_limit", "rate_limit", "hang"], 3000, 10_000),
    (["rate_limit", "hang"], 2500, 6_000), (["connect_error", "hang"], 0, 6_000), (["ok"], 0, 10_000)])
def test_gateway_keeps_its_deadline(script, retry_after, deadline):
    clock = wire.SimClock()
    provider = wire.ScriptedProvider(script, retry_after_ms=retry_after)
    bugged_gateway.handle([rv.Target("t", provider)], clock, check, rv.Budget(max_attempts=3, deadline_ms=deadline))
    assert clock.now <= deadline, (f"HINT: compare the clock with the promise; finished at {clock.now:.0f} ms "
                                   "(needs your recovery.classify/decide and stream first)")
