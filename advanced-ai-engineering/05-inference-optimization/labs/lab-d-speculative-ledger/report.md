# Lab Report — Module 05, LAB D: Speculative Decoding Reward/Cost Surface

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: with `iid_speedup`, predict the best proposal length and its speedup for the easy, hard, and mixed domains at batch 1. Then predict what batch 64 does to it.
- Section 2: state the distribution contract of what you ran (exact, greedy-equivalent, approximate, or unverified) and the check that supports it.
- Section 4: the exact joint table for gamma = 2, and the total variation when a rejection is resampled from the target.
- Section 4: sum(T)/sum(A) and mean(T/A) on the same records for three cells, with the difference explained in one sentence.
- Section 5: where does the i.i.d. formula miss, and which of its assumptions is broken there?
- Section 6: the planted bug: the measurement that exposed it, the expected and observed value, the root cause in one sentence, and which assumption in Lesson 5.5 it breaks.
- Section 7: your enable/disable table by domain, draft, and batch, with the held-out speedup. What would make you turn it off in production?
- Section 7: a longer proposal also makes longer gaps between client events. Report longest_gap_ms next to the speedup you chose.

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
