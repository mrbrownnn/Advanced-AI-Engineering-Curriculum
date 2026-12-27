# Lab Report — Speech Module 02, LAB A: Frame-Count and Padding Conformance

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: write down, by hand, the centered count, the snip count and the edge frames for 300, 16,000, 16,050 and 116,800 samples. Then state the pad-mode hypothesis so that one changed interior frame would refute it.
- Section 1: which clip will differ most at the edges, and by which statistic?
- Section 4: the table of predicted and changed frames. State how many clips had two edge frames at the end and how many had one.
- Section 4: the maximum difference in dB and as a share of peak power. They rank the clips differently. Explain why.
- Section 5: for which clip lengths is "two frames at each end" true? Give the condition on the length.
- Section 6: what happened when you compared a symmetric and a periodic window with the same edge/interior split?
- Section 7: frame labels were made on the snip grid and are applied to centered features. Give the shift in milliseconds and the frames without a label.
- Section 8: what did you not check, because librosa and Kaldi were not run here?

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
