"""Run your suite against the three mock configurations.

These are MOCK results. sdk_default encodes a static reading, so its failures
follow from the fixture. Whether the real SDK behaves so is what sdk_run/ tests.
    python experiments/run_suite.py
    LAB_IMPL=solution python experiments/run_suite.py
"""
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

sys.path.insert(0, str(LAB / "fixtures"))
labkit.use_impl(LAB)
from suite import run_suite  # noqa: E402
from target import CONFIGS, MockTarget  # noqa: E402

rows, summary = [], {}
for name, config in CONFIGS.items():
    result = run_suite(lambda c=config: MockTarget(c))
    for rid, o in result["outcomes"].items():
        rows.append({"config": name, "requirement": rid, "passed": o.passed, "observed": o.observed})
        print(f"{name:13s} {rid:19s} {'pass' if o.passed else 'FAIL'}  {o.observed}")
    summary[name] = {"coverage": result["coverage"], "conformant": result["conformant"]}
    print(f"{name}: {summary[name]}")

path = labkit.write_run(LAB, "conformance-mock", rows, {
    "question": "Which relied-on requirements does each configuration meet?",
    "workload": {"target": "MockTarget", "configs": list(CONFIGS)},
    "aggregated_metrics": summary,
    "known_limitations": ["mock target; no SDK was run", "sdk_* configs encode a static reading"],
})
print(f"wrote {len(rows)} rows to {path}")
