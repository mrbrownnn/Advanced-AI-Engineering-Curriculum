# Lab Report — Speech Module 03, LAB A: Frame Arithmetic and Config Audit

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: predict the frame counts for 399, 400, 16000 and 16100 samples, for both kernel lists. Then predict the share of non-whole-second lengths where the two lists disagree.
- Section 1: predict how late the last word of a 60 s clip is when a frame index is converted at 1/49 s per frame.
- Section 4: the audit table (receptive field, jump, mismatches, first mismatch) for each config in `fixtures/configs.json`.
- Section 5: which test clips would have hidden the kernel mismatch? Which single length would have exposed it?
- Section 6: the planted bug: the measurement that exposed it, the expected and observed value, the root cause in one sentence, and the chunk sizes where the frame count alone would hide it.
- Section 7: a team reports timestamps that are early, not late. Which of the errors in this lab can cause that, and which cannot?
- Section 8: the `_get_feat_extract_output_lengths` comparison on real checkpoints, or a statement that you did not run it.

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
