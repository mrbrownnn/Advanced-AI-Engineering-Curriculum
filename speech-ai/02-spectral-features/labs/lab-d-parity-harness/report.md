# Lab Report — Speech Module 02, LAB D: Cross-Library Parity Harness and Checkpoint Contract

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: for each field you will toggle, write the stage where it must first show and whether the shape changes.
- Section 1: predict the order of repairs in the migration from the torchaudio defaults of the Lesson 2.6 table.
- Section 1: which toggles do you expect to raise the toy error rate, and which not? Commit to a ranking.
- Section 4: parity between the two implementations per stage and per clip. Where is 1e-5 not met, and at which stage does the gap appear?
- Section 4: the toggle table: first stage, edge and interior difference, toy error rate with the paired interval, for both checkpoints.
- Section 5: the largest feature difference and the largest error change belong to different toggles. Which, and why?
- Section 6: the wrong bin count, the missing trim, and the loud neighbour in a batch. Which of the three raises an error?
- Section 7: your tolerance per stage and your list of parity clips for CI, with one sentence of evidence for each clip.
- Section 8: the filled contract manifest for your real frontend (Lesson 2.6 table), each field marked verified, assumed, or unknown.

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
