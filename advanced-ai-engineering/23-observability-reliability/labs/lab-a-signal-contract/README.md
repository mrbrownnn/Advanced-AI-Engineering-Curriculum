# LAB A — Signal Contract and Pinned Source Trace

**Hardware**: CPU
**Effort**: 3h; source trace separate (shared 2h budget)

Spec: [README §06 LAB A](../../README.md#06-engineering-labs) (Lessons 23.1, 23.6).

## Situation

A request enters a gateway, goes to an orchestrator, and calls a model provider (maybe
twice) and sometimes a tool. Your dashboards are built from spans. Someone is about to
rename one attribute, a proxy sometimes drops headers, and a colleague turned on prompt
capture "only on the 1% we sample". Find out what your telemetry can still answer.

Everything is synthetic. The attribute names (`app.gen.*`) and revisions (`synthetic-r1`,
`synthetic-r2`) are made up. No real SDK or collector runs.

## PREDICT gate

Commit `report.md` §1-2 before running `experiments/run_signals.py`. Predict orphan rate
for a lost header at each hop, the hard-coded query's parity on a mixed fleet, and captured
content bytes at 1% trace sampling.

## What to build (`starter/`, in this order)

1. `propagation.py`: W3C `traceparent` version 00.
2. `mapping.py`: queries ask for canonical keys; the span's revision picks the name.
3. `signals.py`: emit the span tree, the request ledger and content records; then measure
   orphan rate, contract completeness and content bytes.

`fixtures/pathsim.py` (provided) makes the traffic, including retries and cancellations.

## Coverage of §06

In code: retry, cancellation, propagation break, convention revision, content opt-in;
orphan rate, completeness, query parity, content bytes. On paper (`report.md`): the signal
contracts and the pinned source trace. Not covered: instrumenting a real application with a
real SDK, collector or exporter. Do that separately and label it as executed evidence.

## BREAK

Run the experiment. Then add one more revision of your own that also changes a **unit or
meaning** (for example, output tokens that now include reasoning tokens) and show whether
a name mapping alone keeps the query correct. State what else the mapping would need.

## Run

```bash
cd 23-observability-reliability/labs/lab-a-signal-contract
python -m pytest tests -q
python experiments/run_signals.py          # results/<stamp>-signals/
```

Instructor: `LAB_IMPL=solution python -m pytest tests -q`.

## Submit

`report.md` (§1-2 committed first), your `starter/`, and the `results/` directory you cite.
