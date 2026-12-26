"""Lab A experiment: break propagation, rename an attribute, turn on the content hook.

    python experiments/run_signals.py
    LAB_IMPL=solution python experiments/run_signals.py
"""
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
sys.path.insert(0, str(LAB / "fixtures"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
import mapping  # noqa: E402
import signals  # noqa: E402
from pathsim import generate  # noqa: E402
from signals import Config, instrument  # noqa: E402

reqs = generate(5000, seed=11)
truth = sum(a.output_tokens for r in reqs for a in r.attempts)
half = len(reqs) // 2
cases = {
    "baseline": [Config()],
    "lost_header_at_attempt": [Config(broken_hop="attempt")],
    "lost_header_at_orchestrator": [Config(broken_hop="orchestrator")],
    "renamed_fleet_r2": [Config(revision="synthetic-r2")],
    "mixed_fleet_r1_r2": [Config(), Config(revision="synthetic-r2")],
    "content_hook_1pct_traces": [Config(content_hook=True, sample_fraction=0.01)],
}
rows = []
for name, cfgs in cases.items():
    parts = [reqs] if len(cfgs) == 1 else [reqs[:half], reqs[half:]]
    tel = [instrument(p, c) for p, c in zip(parts, cfgs)]
    spans = [s for t in tel for s in t.spans]
    sampled = cfgs[0].sample_fraction < 1
    row = {"case": name, "requests": len(reqs), "spans": len(spans),
           "orphan_rate": round(signals.orphan_rate(spans), 4),
           "completeness": round(signals.contract_completeness(spans), 4),
           "content_bytes": sum(signals.content_bytes(t) for t in tel),
           "mapped_parity": None if sampled else round(mapping.total_output_tokens(spans) / truth, 4),
           "hardcoded_parity": None if sampled else round(mapping.hardcoded_total_output_tokens(spans) / truth, 4)}
    rows.append(row)
    print(row)

path = labkit.write_run(LAB, "signals", rows, {
    "question": "Which queries and measures survive a lost header, a rename and a content hook?",
    "workload": {"requests": len(reqs), "seed": 11},
    "aggregated_metrics": {"cases": rows},
    "known_limitations": ["synthetic path and attribute names", "no real SDK or collector ran"],
})
print(f"wrote {path}")
