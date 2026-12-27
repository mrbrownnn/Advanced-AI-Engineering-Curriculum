# Lab Report — World Models Module 05, LAB B: Safety Governor Under an Untrusted Policy

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: for each of the seven checks, predict which limit is violated, and by which policy, when only that check is removed.
- Section 2: the declared fault set, the scene, and the number of episodes behind your zero.
- Section 4: the fault-injection table: violations, reasons, success with its Wilson interval, SPL, and progress per policy.
- Section 4: the ablation table, single checks and pairs.
- Section 5: which checks were redundant? Would you delete them? Give the reason.
- Section 6: endpoint checking against path checking, linked to Incident WM5.1. Then your own extra policy and what it found.
- Section 7: the watchdog limit for your robot speed, derived from the distance budget, and the measured stopping distance.
- Section 7: the speed limit near people, the assumed walking speed, and what happens when the person is faster.
- Section 8: residual risks that you did not test. Name the signal that would reveal each.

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
