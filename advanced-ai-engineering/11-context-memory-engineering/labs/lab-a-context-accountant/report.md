# Lab Report — Module 11, LAB A: Context Accountant and Admission Gate

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Before running: which content will characters/4 under-count most, and which will it over-count? Give a sign and a rough size for each stratum.
- Before running: can one margin rate for all content keep unsafe admits below 5% without rejecting most requests that fit? State the numbers that would prove you wrong.
- Results: error table for both tokenizer revisions; unsafe admits, false rejects and unused margin per policy; what happens to margins fitted on the other revision.
- One stratum may dominate the single worst-case rate. Repeat the argument without it. Does the conclusion hold?
- BREAK: the bug in `bugged_margin.py` in one sentence, the measurement that showed it, and the size of the effect.
- Reconcile the Lesson 11.1 ledger: placed + reserve + margin + unallocated = limit, with the dropped IDs.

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
