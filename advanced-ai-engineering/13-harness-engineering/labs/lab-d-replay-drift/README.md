# LAB D — Replay and Drift Detection

**Hardware**: CPU
**Effort**: 3h

Spec: [README §06 LAB D](../../README.md#06-engineering-labs) (Lesson 13.6, Incident 13.1).

## Situation

Something in the harness or behind the endpoint will change: a serializer, an adapter, a
schema dialect, a model revision under the same name. Dashboards show final outcomes. You
want evidence that says *that* something changed and *where*, without storing user text.

`starter/pipeline.py` is provided: a one-tool pipeline with nine switchable changes, two of
them harmless. Read its docstring for the record layout. All behaviour is seeded and
simulated.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`. For each change in
`pipeline.CHANGES`, predict who notices first: probes, outcome monitor, or nobody.

## What to build (`starter/replay.py`)

Stable views and digests, a privacy-safe manifest, the earliest diverging boundary, the
amplification report, critical-path latency, an outcome monitor, and the canary decision.

## BREAK

- The two `noop_*` changes must not alert. Exact byte comparison will.
- `degraded` is broken on purpose. It must be caught.
- One change gets past the shipped probes. Find which, then add a fixture to
  `fixtures/probes.json` that catches it. Say why you would have thought of that fixture
  before the incident, or admit you would not.
  (`test_probes_see_only_what_they_exercise` expects the shipped four, so run it before you
  edit, or keep your fixture in a second file.)

## Run

```bash
cd 13-harness-engineering/labs/lab-d-replay-drift
python -m pytest tests -q
python experiments/run_drift.py     # writes results/<stamp>-drift/ (several seconds)
```

## Coverage of the spec

| §06 item | Here | Left to you |
|---|---|---|
| Manifests, validation, usage, timing, status | built; timing is a fixed simulated number | real spans, retention and redaction policy |
| One-at-a-time changes | seeded, including no-op and degraded | your own deployment |
| Detection delay, attribution, harm, false alerts | measured on the simulation | production traffic |
| Canary and rollback | decision rule and boundary evidence | an executed rollback |
| Reproducibility limits | wording varies per run; model revision is hidden | state yours |

## Submit

`report.md`, your `starter/`, the `results/` directories you cite, and one replay manifest.
