# Lab Report — Speech Module 01, LAB D: Ingestion Contract Guard and Release

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: for each of the seven faults, name the rule that you expect to catch it. Name one fault that you expect no §06 statistic to catch.
- Section 1: predict the symbol error rate change for upsampled 8 kHz audio and for native audio low-passed at 4 kHz, and the share of the gap that the low-pass reproduces.
- Section 4: the detection matrix (rules by faults), with false alarms on 100 clean clips. 0 of 100 is not a rate of zero: give an upper bound.
- Section 4: paired SER changes with intervals for all faults. Which fault costs a lot and passes the guard? Which fault breaks rules and costs nothing on one recogniser?
- Section 5: the hole rule was added after seeing the misses. What did it cost on clips unlike the calibration set?
- Section 6: the planted bug: where in the array the difference sits, its size, the root cause in one sentence, and why no guard rule can see it.
- Section 6: header rate against measured bandwidth on the mixed corpus. How many narrowband files did each find?
- Section 7: Incident 01.1: the first divergent stage, and the one-stage swaps that support it.
- Section 7: what would you add to the manifest so that a changed library version is visible without a replay?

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
