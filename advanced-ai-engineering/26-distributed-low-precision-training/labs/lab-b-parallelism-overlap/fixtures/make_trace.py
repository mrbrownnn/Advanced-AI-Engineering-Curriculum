"""Rebuild the two fixture traces. SYNTHETIC. Run from the lab directory: python fixtures/make_trace.py"""
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "starter"))
from tracegen import build  # noqa: E402

FOUR = [[7, 6], [5, 4], [3, 2], [1, 0]]
if __name__ == "__main__":
    for name, collectives in (("step.trace.json", True), ("step_quiet.trace.json", False)):
        events = build(FOUR, contention=1.2, collectives=collectives)
        (HERE / name).write_text(json.dumps({"traceEvents": events}, indent=1) + "\n", encoding="utf-8")
