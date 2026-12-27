"""Lab D: tool policies, mute, filler and speculation on the same scripted utterances.

Callers, detectors and service times are simulated (scripts.py).

    python experiments/run_policies.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from controller import Policy  # noqa: E402
from ledger import (expected_saving, expected_waste, measured_rates, passed, stale_bookings,  # noqa: E402
                    tool_latency)
from scripts import CATEGORIES, Times, make_script  # noqa: E402
from sim import run_utterance  # noqa: E402

SCRIPT = make_script(100, seed=1)
rows, out = [], {}


def cell(name, policy, times=Times(), log=True):
    logs = [run_utterance(u, policy, times) for u in SCRIPT]
    tool = [x for x in logs if x.needs_tool]
    calls = [tool_latency(x) for x in tool if x.tool_calls]
    s = {"stale": sum(map(stale_bookings, logs)),
         "stale_by_category": {c: sum(stale_bookings(x) for x in logs if x.category == c) for c in CATEGORIES},
         "pass_at_1": float(np.mean([passed(x) for x in tool])),
         "answer_p50": float(np.median([x.answer for x in tool])),
         "answer_p95": float(np.percentile([x.answer for x in tool], 95)),
         "first_response_p50": float(np.median([x.first_response for x in tool])),
         "early_calls": float(np.mean([c < 0 for c in calls])),
         "withdrawn_audio": sum(x.withdrawn_audio for x in logs),
         "turns_with_overlap": sum(x.overlap_ms > 0 for x in logs), **measured_rates(logs)}
    out[name] = s
    rows.extend({"cell": name, "uid": x.uid, "category": x.category, "bookings": x.bookings, "answer": x.answer,
                 "first_response": x.first_response, "tool_calls": x.tool_calls} for x in logs if log)
    by = {k: v for k, v in s["stale_by_category"].items() if v}
    print(f"{name:34s} stale {s['stale']:3d}  pass@1 {s['pass_at_1']:.3f}  answer p50 {s['answer_p50']:5.0f} p95 "
          f"{s['answer_p95']:5.0f}  first {s['first_response_p50']:5.0f}  early calls {s['early_calls']:.2f}  "
          f"overlap {s['turns_with_overlap']:3d}  q {s['q']:.2f} f {s['f']:.2f} waste {s['waste']:.2f}  {by}")
    return logs


print(f"{len(SCRIPT)} utterances, {len(SCRIPT) * 5 // 6} of them need one booking")
cell("no eager start", Policy(eager=False))
for tools in ("preemptive", "cancel", "confirmed"):
    cell(f"eager, {tools}", Policy(tools=tools))
cell("eager, confirmed, filler", Policy(tools="confirmed", filler=True))
print("\nmute against cancel-and-retry; the booking becomes real at a fraction of the tool time")
for effect in (0.0, 0.5, 1.0):
    for mute in (False, True):
        cell(f"effect at {effect}, {'mute' if mute else 'listen'}", Policy(tools="confirmed", mute=mute),
             Times(effect_at=effect))
print("\nBREAK")
for name, times in {"slow tool, 1.2 s": Times(tool=1200), "tool fails once": Times(tool_fails_once=True)}.items():
    for mute in (False, True):
        cell(f"{name}, {'mute' if mute else 'listen'}", Policy(tools="confirmed", mute=mute), times)

print("\nspeculation ledger, tool-cancel rule: predicted q(1-f)*head start against the paired saving per eager event")
ledger = {}
for confirm in (300, 500, 800, 1200, 2000):
    times, head = Times(confirm=confirm), confirm - Times().eager
    plain = cell(f"confirm {confirm}, no eager", Policy(eager=False), times, log=False)
    fast = cell(f"confirm {confirm}, eager", Policy(), times, log=False)
    r = measured_rates(fast)
    saved = sum(a.answer - b.answer for a, b in zip(plain, fast)) / r["eager"]
    ledger[confirm] = {"head_start": head, "predicted": expected_saving(r["q"], r["f"], head), "measured": saved,
                       "predicted_waste": expected_waste(r["q"], r["f"]), "waste": r["waste"]}
for confirm, x in ledger.items():
    print(f"confirm {confirm:5d}  head start {x['head_start']:5.0f}  predicted saving {x['predicted']:6.1f}  "
          f"measured {x['measured']:6.1f}  waste {x['waste']:.2f}")
path = labkit.write_run(LAB, "policies", rows, {
    "question": "Which tool policy avoids stale bookings, what does it cost, and when does speculation pay?",
    "workload": {"configuration": f"{len(SCRIPT)} scripted utterances, {len(CATEGORIES)} categories in equal shares"},
    "aggregated_metrics": {"cells": out, "speculation": ledger},
    "known_limitations": ["simulated services and detectors", "equal category shares are a stress mix, not traffic",
                          "the LLM always extracts the last city it heard"]})
print(f"wrote {len(rows)} rows to {path}")
