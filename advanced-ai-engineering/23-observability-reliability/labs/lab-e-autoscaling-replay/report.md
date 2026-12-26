# Lab Report — Module 23, LAB E: Delayed Autoscaling and Useful-Capacity Replay

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## 1 PREDICTION (commit before running)

- **Claim under test** (atomic; population, boundary, estimand; label O/D/H):
- **Predicted result** (quantitative, with units and direction):
- **Why** (mechanism you expect):
- **Falsifier** (the observation that would prove the prediction wrong):
- **Confidence** (0–100%):

## 2 DESIGN

- Independent variables:
- Dependent variables:
- Controlled variables:
- Experimental unit and `n` (what was independently assigned?):
- Confounders and mitigation:
- Practical threshold (smallest effect that changes a decision):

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

## 8 LIMITATIONS & TRANSFER

What this result does **not** support. Under which workload would the
conclusion change?

## E TIMELINE

Plot or tabulate, for one seed: recommendation (desired), current, ready, useful, queue.
Mark first sample that shows the burst, first recommendation, first pod creation,
engine-ready and first useful completion.

| Variant | Offered miss | Time to capacity | Peak queue | Idle replica-s |
|---|---|---|---|---|

## E SOURCE TRACE

Kubernetes `3197813cc57dfb94631f8f20bbb8fc5b5bb4e763`,
`pkg/controller/podautoscaler/replica_calculator.go`; Knative
`c5e9503ca03323ba34a18715078148db31193634` (files listed in module README §05). Static
reading only; write "not established" where the code you read does not settle it.

1. How do `GetResourceReplicas` / `calcPlainMetricReplicas` group ignored, missing and
   unready pods? Which fill value applies to missing pods on scale-up and on scale-down?
2. What does `getUsageRatioReplicaCount` do at zero replicas, and what does that helper
   alone not establish?
3. In Knative, follow `ResolveMetricTarget`, the panic-window construction and
   `(*autoscaler).Scale`. Where does this lab's `KpaState` simplify them?
