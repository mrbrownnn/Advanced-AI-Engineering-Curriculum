# Lab Report — Vision-Language Module 10, LAB D: Visual Contrastive Decoding Against Matched Controls

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: will greedy VCD beat a logit bias with the same yes-ratio? By how much, on which split?
- Section 1: which share of VCD's gain over plain sampling will the constraint alone recover?
- Section 2: which baseline belongs to which method? Name one comparison that mixes two changes.
- Section 4: all five metrics for each method, with the change in yes-ratio, and the gap to the matched control with its interval.
- Section 4: place each method on the curve of accuracy against yes-ratio from the bias sweep. On, above or below?
- Section 4: the flip table next to a/k. Where does a/k leave the range 0 to 1, and which assumption failed?
- Section 5: does VCD raise recall here, as in the paper's table? What does your noisy branch believe when it sees noise?
- Section 6: the planted bug: which rows of the caption table are suspicious, what the step table shows, the root cause in one sentence, and why POPE did not reveal it.
- Section 6: with the bug present, which correct-looking claim could the author still make from the sampled captions?
- Section 7: captions: what does VCD cost in recall, prefills and time?
- Section 8: which of your conclusions would you repeat for a real model without running it?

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
