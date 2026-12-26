# Lab Report — Module 06, LAB D: Adaptive Budget Controller Under Cost and SLO

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Before running: the smallest gain that justifies a router, the largest accepted group drop, the deadline, and the result that would make you keep the uniform policy.
- Feature manifest: for each feature, when it is available, its root sources, and your decision.
- Policy frontier: gain with interval at each budget against the best feature-free mix. State both budgets in accelerator-seconds.
- Where the router loses to the mix, what can the mix do that the router cannot?
- Group effects: accuracy per group against the baseline. Is the policy creditable under your own constraint?
- Ledger per route: total work and critical path, and the number of workers assumed.
- Loaded test: utilization, goodput, delivered share, waste and tail for each policy. Name the point where the ranking of the policies changes.
- Canary and rollback: population, metric, threshold, duration, and who is protected. What do you do during a burst?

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
