import toynet
from bugged_controller import run_tool
from ledger import Ledger

PRICE = 10_000


def run(outcomes, principal_limit=1_000_000):
    led = Ledger(1_000_000, principal_limit)
    server = toynet.ToolServer(PRICE, outcomes)
    out = run_tool(led, "alice", "e1", server)
    return led, server, out


def test_ledger_agrees_with_the_bill():
    for outcomes in ([True], [False, True], [False] * 3 + [True], [False] * 6):
        led, server, out = run(list(outcomes))
        assert out["attempts"] == server.billed_attempts
        assert led.committed("alice") == server.bill, "HINT: compare the server's bill with the ledger"
        assert led.reserved("alice") == 0


def test_spend_never_passes_the_limit():
    led, server, out = run([False] * 6, principal_limit=50_000)
    assert server.bill <= 50_000, "HINT: every physical attempt needs money set aside before it happens"
    assert out["rejected"] == "principal"
