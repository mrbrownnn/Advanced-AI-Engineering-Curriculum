# Lab Report — Module 15, LAB D: End-to-End Evaluation Pipeline

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## 1 PREDICTION (commit before running)

- **Claim under test** (atomic; population, boundary, estimand; label O/D/H):
- **Predicted result** (quantitative, with units and direction):
- **Why** (mechanism you expect):
- **Falsifier** (the observation that would prove the prediction wrong):
- **Confidence** (0–100%):

Lab prompts:
- Which injected faults will accepted-only scoring miss? Will any make it look better?
- Will any fault escape the offered-success suite too? Which stage catches it?
- In the "incident" candidate (higher quality, more timeouts on hard requests), what will the offline
  suites and the online test each say?

## 2 DESIGN

- Independent variables:
- Dependent variables:
- Controlled variables:
- Experimental unit and `n` (what was independently assigned?):
- Confounders and mitigation:
- Practical threshold (smallest effect that changes a decision):

Lab prompts: fix thresholds (quality, latency, cost), the margin, the guardrails,
the assignment and exposure unit, the sample-ratio check and the rollback rule. Draw the evaluation
DAG.

## 3 ENVIRONMENT

```yaml
hardware: CPU | COLAB(<gpu>) | TRACE
os: _
python: _
packages: _          # pinned versions
commit: _            # git rev-parse HEAD
dirty_tree: _        # git status --porcelain empty?
seeds: _
```

## 4 RESULTS

Raw data path(s), checksums, and the aggregation command. Tables with
uncertainty at the correct unit. State quantile convention and failure
semantics.

Lab artifacts: the offered-outcome ledger summary by state; offline deltas next to
online deltas for completion, latency, cost, safety and session success; the stage table (cost, found,
unique, false blocks, unstable candidates, escapes, cost to detect); harness-style against block
standard error with the block key named; rollout and rollback decision.

## 5 PREDICTION vs OBSERVATION

| Prediction | Observed | Gap | Explanation of gap |
|---|---|---|---|

Was the falsifier triggered? What did you learn that you did not expect?

## 6 BREAK

What you broke, what the system did, which invariant/test caught it (or why
nothing did).

## 7 EXPLAIN / IMPROVE / FALSIFY

Competing explanations, the discriminating measurement, the change you made,
and the same-boundary remeasurement.

For Incident 15.1: list competing hypotheses, the discriminating test for each, and
the diagnosis the evidence supports.

## 8 LIMITATIONS & TRANSFER

What this result does **not** support. Under which workload would the
conclusion change?

TODO_VERIFY list: every claim that needs a real system, real users or the real
harness.
