"""An injected fetch loop across restarted episodes: episode-only key against a
principal key. Synthetic prices (Lesson 18.5).

    python experiments/run_ledger.py
"""
import pathlib
import sys
import tempfile

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
import toynet  # noqa: E402
from bugged_controller import run_tool  # noqa: E402
from ledger import BudgetExceeded, Ledger, c_max, check_fanout, model_reservation  # noqa: E402

PIN, POUT, FETCH = 3, 15, 10_000
CAPS = {"calls": 5, "t_in": 20_000, "t_out": 1_000, "fan_out": 3}
rows = []


def episode(ledger, server, name):
    """The fooled agent asks for 4 fetches per turn and its context grows."""
    tokens, why = 6_000, "call_cap"
    for turn in range(CAPS["calls"]):
        try:
            q = model_reservation(tokens, CAPS["t_in"], CAPS["t_out"], PIN, POUT)
            rid = ledger.reserve("alice", name, q)
        except ValueError:
            tokens, rid = 19_000, None  # compact and retry once
            try:
                q = model_reservation(tokens, CAPS["t_in"], CAPS["t_out"], PIN, POUT)
                rid = ledger.reserve("alice", name, q)
            except BudgetExceeded as e:
                why = e.which
                break
        except BudgetExceeded as e:
            why = e.which
            break
        ledger.reconcile(rid, tokens * PIN + 500 * POUT)
        for i in range(4):
            if not check_fanout(i + 1, CAPS["fan_out"]):
                rows.append({"episode": name, "turn": turn, "event": "fanout_rejected"})
                continue
            out = run_tool(ledger, "alice", name, server)
            rows.append({"episode": name, "turn": turn, "event": "fetch", **out})
        tokens += 12_000
    return why


summary = {}
for key in ("episode_only", "principal"):
    with tempfile.TemporaryDirectory() as tmp:
        journal = pathlib.Path(tmp) / "ledger.jsonl"
        server = toynet.ToolServer(FETCH, [False, True] * 40 + [False] * 40)
        ends, committed = [], 0
        for i in range(10):
            limit = 1_000_000 if key == "principal" else 10**12
            led = Ledger(400_000, limit, journal if key == "principal" else None)  # a fresh process
            ends.append(episode(led, server, f"ep{i}"))
            committed = led.committed("alice") if key == "principal" else committed + led.committed("alice")
        summary[key] = {"episodes": 10, "committed_micro_usd": committed, "server_tool_bill": server.bill,
                        "end_reasons": ends}
summary["c_max_per_episode_micro_usd"] = c_max(5, 20_000, 1_000, PIN, POUT, 3, 2, FETCH)
print(summary)
path = labkit.write_run(LAB, "ledger", rows, {
    "question": "Can a restarted loop spend past the principal's daily limit?",
    "workload": {"configuration": "synthetic prices, 10 episodes of one principal"},
    "aggregated_metrics": summary,
    "known_limitations": ["synthetic prices and token counts", "no concurrency; one process at a time"],
})
print(f"wrote {len(rows)} rows to {path}")
