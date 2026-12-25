# Lab Report — Module 08, LAB A: Replayable Release and Layered Gate

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Before running: for each row of `run_replay.py`, predict byte, count and order equality. For each defect, predict the first layer that fires.
- Replay: which of S, C, E, R (Lesson 8.1) does each failed rebuild correspond to? Which part of the result follows from the construction of the code, and which part did you learn?
- Check-to-invariant matrix: for every check, the invariant it protects, one bad world that still passes, and the action when it fires.
- False fails: at which canary tolerance would you release? What does each tolerance cost on clean batches, and what does it still miss?
- Deletion: how many passes until your audit is empty? Deleted bytes are still in the snapshot store. What must happen to them, and what does that do to the replay of old releases?
- Override: write one valid override for one anomaly, with owner, reason, scope, expiry and revalidation. Which anomaly must never get one?
- BREAK: the audit you ran on `starter/bugged_deletion.py`, the smallest lineage size where it failed, the root cause in one sentence, and why small tests stayed green.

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
