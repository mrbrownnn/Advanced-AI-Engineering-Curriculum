# Lab Report — Module 10, LAB A: Incremental Index Visibility and Delete Convergence

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Before running: for each apply rule (atomic, check-then-write, last-writer-wins), predict how many of 1,000 histories end in the wrong state, with and without races. Predict the shortest safe tombstone retention when no delivery is later than 60 s.
- Decide Lesson 10.2 guided-practice trace (b) and mastery events 1-9 on paper first. Which event would last-writer-wins get wrong?
- Report acknowledgement and visibility lag as p50/p95 per path. State the probe window with every stale fraction.
- BREAK: which measurement separated index lag from the defect in `bugged_cache.py`? Give the root cause in one sentence, and the stale fraction before and after your fix.
- Rollback: version 6 of a document is bad. Show what your ledger decides if you re-send version 5. What must the source send instead, and what is the recovery time measured from?
- Which results in this lab are true for any correct implementation, and which depend on the random delays?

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
