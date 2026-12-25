# Lab Report — Module 17, LAB D: Powered Canary and State-Aware Rollback

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## 1 PREDICTION (commit before running)

- **Claim under test** (atomic; population, boundary, estimand; label O/D/H):
- **Predicted result** (quantitative, with units and direction):
- **Why** (mechanism you expect):
- **Falsifier** (the observation that would prove the prediction wrong):
- **Confidence** (0–100%):

Declare here: assignment unit, graded fractions, horizon, number of looks, stop rules, ramp gate, tau.

- Detection rate at the target horizon and at 20 minutes for a 2-point drop, equal and unequal arms.
- False-alarm rate with ten unadjusted looks.
- False-alarm rate when sessions are analyzed as rows (ICC 0.3).
- What will still be unreadable after your rollback?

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

## Lab-specific questions (answer after running)

1. Did any design miss its declared rate beyond Monte Carlo uncertainty? What does that falsify?
2. Which rule authorizes a ramp, and which only stops exposure?
3. What did before/after report when the true effect was zero?
4. Give the reader/writer compatibility table and the rollback action for each artifact.
5. Plan shadow, 1%, 10%, 50% stages: guardrails, n_c, n_k, duration, abort thresholds, who can override.
6. Latest safe start for the 60-day and 90-day notices, and the risk you would have to accept if late.
