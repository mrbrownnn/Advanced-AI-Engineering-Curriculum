# LAB D — Router, Cascade, Shift, and Decision Frontier

**Hardware**: CPU
**Effort**: 3.5h (source trace separate)

Spec: [README §06 LAB D](../../README.md#06-engineering-labs) (Lessons 22.5 and 22.6).

## Situation

A router picks a model before generating. A cascade generates cheaply, checks the
answer, and escalates. Traffic is about to shift toward tasks the cheap model gets
wrong. Which policy's cost per success suffers more, and which may you still ship?

This is a **simulation**: each synthetic task carries what each model would do, so
all policies are compared on the same items. Costs and latencies are invented.

**Artifact reuse:** this lab imports `wilson` from your LAB C `accounting.py`.

## PREDICT gate

Commit `report.md` §1-2 before running `experiments/run_shift.py`. The claim to
test: on a weak-model-hard shift, cascade escalation and wrong acceptance rise, and
cascade cost per success rises more than a fixed-share router's (**H**, `CLM-024`).
Say whether you mean the rise in USD or in percent.

## What to build (`starter/`)

- `policies.py`: threshold rule, share calibration, always-strong, router, cascade.
- `frontier.py`: summaries with intervals and P95, paired difference, the analytic
  cascade model, and the gate-then-rank choice.

Provided: `tasks.py` (tasks, costs, traffic mix, load).

## BREAK and FALSIFY

1. Search for a shift where cascade cost per success rises no more than the
   router's. Vary verifier errors, strong price and router share. Keep null results.
2. Compare a router that holds its **share** with one that holds its **threshold**.
3. Raise the load until the cascade breaks the latency ceiling.

The experiment gates at success LCB >= 0.80 and P95 <= 3.0 s. These are choices of this lab; the floor is lower
than Lesson 22.6's because these synthetic tasks are harder.

## Covered here, and left to you

Covered: traffic mix, threshold, strong share, verifier t/f, model costs, latency
load; route and escalation share, false accepts, paired success interval, P95, cost
per success; the Lesson 22.6 feasibility table.

Left to you: the static trace of the pinned RouteLLM commit (README §05), real
held-out traffic with graded answers, and loaded latency from a real system. The
Lesson 22.6 prefix-hit flip point is not reproduced: the lesson does not give the
cost breakdown of its cached router.

## Run

```bash
cd 22-ai-economics/labs/lab-d-router-cascade-shift
python -m pytest tests -q              # your starter/
python experiments/run_shift.py        # results/<stamp>-shift/{raw.jsonl,result.yaml}
```

## Submit

`report.md` (sections 1-2 committed first), your `starter/`, a decision record with
rollback triggers, and the `results/` directories you cite.
