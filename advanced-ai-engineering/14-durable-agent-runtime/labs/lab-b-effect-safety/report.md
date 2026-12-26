# Lab Report — Module 14, LAB B: Effect Safety and Compensation

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Before running: for both receivers predict (a) whether any interleaving of two identical deliveries debits twice, (b) how many of its crash boundaries leave a wrong balance after one retry.
- Effect ledger and duplicate/loss matrix: one row per W1-W4, C1-C3, R1 with durable prefix, receiver state, recovery action and result (from your run), for the atomic receiver.
- Reconciliation procedure: write the steps an operator follows for an unknown outcome, including when to escalate.
- The atomic result follows from assuming the transaction is atomic. What would you have to check in a real database to earn that assumption?
- Compensation evidence: for one failed-compensation run, the journal, what is restored, what stays irreversible, and the manual list.
- Stale read is not modelled here. Describe how a lagging read could defeat your recovery and what would prevent it.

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
