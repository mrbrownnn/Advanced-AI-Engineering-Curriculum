# LAB D — Specification-Derived Conformance Suite and Pinned SDK Run

**Hardware**: CPU
**Effort**: 3h (2h implementation, 1h analysis)

Spec: [README §06 LAB D](../../README.md#06-engineering-labs) (Lesson 38.6; also 38.2 and 38.5).

## The situation

Your design relies on seven requirements. "We use the official SDK" is not evidence
that any of them holds. You will write one wire-level check per requirement, prove
the checks can fail, and then run them against a pinned SDK build.

## PREDICT gate

Fill `report.md` §1-2 and commit before running any check against any target.

## Part 1: the suite, against a mock (CPU, provided target)

Fill `starter/suite.py`. `fixtures/target.py` is a mock server with switches:
`conforming`, `sdk_default`, `sdk_hardened`, and one defect per switch. The tests
require that each defect fails exactly its own check.

The `sdk_*` configurations copy the static reading in Lesson 38.6. Their failures
follow from how the fixture was written. **They are not evidence about the SDK.**
Part 1 shows only that your suite can detect each divergence.

## Part 2: the pinned SDK run (your work)

See [`sdk_run/`](sdk_run/README.md). It is **not executed by the author**. This is
the only part that can support or falsify CLM-071.

## Part 3: source reading (TRACE)

Answer the trace questions in `report.md` at the pinned commit. Mark every
statement static or executed.

## BREAK and falsify

1. A predicted divergence that behaves as required under defaults falsifies the
   static reading. Find the missed path.
2. Register two tools with one name and assert which runs.
3. Make the input-schema lookup raise and assert whether the call is served.

## Run

```bash
cd 38-tool-ecosystem-protocols/labs/lab-d-conformance-suite
python -m pytest tests -q
python experiments/run_suite.py
```

Instructor: `LAB_IMPL=solution python -m pytest tests -q`.

## Submit

`report.md` (sections 1-2 committed first), your `starter/suite.py` and SDK
adapter, the `results/` directories you cite, and the captured wire responses.
