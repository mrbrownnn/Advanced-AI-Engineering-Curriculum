# Lab Report — Module 08, LAB B: Attention Decoder Length Failures

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: predict the cap-hit rate at 11, 14, and 20 s. Say which of these numbers is arithmetic and which is a guess about attention.
- Section 1: predict which label dominates for repetitive 8 s sentences.
- Section 2: which behaviour of the toy was fixed by hand before the experiment?
- Section 4: the table of labels, cap hits, diagonality, and symbol error rate by length and kind.
- Section 5: split the hypothesis into two claims, cap hits and non-diagonal alignments. Judge each one for long inputs and for repetitive inputs.
- Section 6: the four breaks. For cap 2000, report what was repaired and what the runaway case now costs in frames.
- Section 7: precision and recall of the length alarm, over all runs and over uncapped runs. What does it miss, and why?
- Section 8: "frames == 1000" is used as proof that the gate did not fire. When is it wrong?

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
