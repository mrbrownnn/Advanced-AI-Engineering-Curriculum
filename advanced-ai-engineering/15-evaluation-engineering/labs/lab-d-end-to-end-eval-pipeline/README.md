# LAB D — End-to-End Evaluation Pipeline

**Hardware**: CPU
**Effort**: 3h

Spec: [README §06 LAB D](../../README.md#06-engineering-labs) (Lessons 15.5, 15.6,
Incident 15.1).

## The situation

The offline dashboard says the new system is better. Users may disagree. You get the
list of offered requests and a raw event log for each system: out of order, with
retries, side effects, abandoned sessions and requests that never finished. Turn that
into a ledger with one row per offered request, score it, run a staged funnel over many
candidate releases, and decide whether a simulated online test can be trusted.

**All traffic is simulated** (`fixtures/simd.py`). No real system, user or cost is
measured. "User outcome" here is session success, a proxy.

## PREDICT gate

Fill `report.md` §1-2 and commit them before running `experiments/`.

## What to build (`starter/`)

- `ledger.py`: offered-outcome ledger, offered metrics and goodput, trajectory success,
  run manifest and its diff, document and block standard errors.
- `funnel.py`: per-stage yield, unique defects, false blocks, escapes, cost to detect.
- `online.py`: unit assignment, mixed exposure, sample-ratio check, arm difference,
  rollout gate.

The docstrings are the contract.

**Artifact reuse:** `experiments/run_pipeline.py` imports your Lab C `release_gate`
(`t_interval`, `block_effects`, `gate_state`). Finish Lab C first. The tests here do
not need it.

## Scope

Covered: the injected failure classes of §06, offered accounting, trajectory effects, a
four-stage funnel (cost, unique yield, false blocks, seed-to-seed instability, escapes,
cost to detect), a simulated A/B test with a logger fault and wrong assignment units,
and an offline gate next to online results.

**Not covered; do these yourself:**

- Run a manifest through the pinned `lm-evaluation-harness` revision of Lesson 15.6 and
  write the Section 09 source trace. The harness is not run here; the manifest says so.
- Shadow or canary a real system, with real latency, cost and delayed outcomes.
- The evaluation DAG, the rollout and rollback plan, and the TODO_VERIFY list, in
  `report.md`.
- Novelty, interference between users and delayed effects are not simulated.

## BREAK

- Score only accepted requests. Which injected faults vanish?
- Turn on each fault in turn. Does any offered request disappear from your ledger?
- Lose B's abandoned users before analysis. What does the online effect say, and which
  check saves you?
- Assign requests instead of users to arms. What is in each user's session now?

## Run

```bash
cd 15-evaluation-engineering/labs/lab-d-end-to-end-eval-pipeline
python -m pytest tests -q                 # your starter/
python experiments/run_pipeline.py        # results/<stamp>-pipeline/
```

Instructor: `LAB_IMPL=solution python -m pytest tests -q`.

## Submit

`report.md`, your `starter/`, and the cited `results/` run directories.
