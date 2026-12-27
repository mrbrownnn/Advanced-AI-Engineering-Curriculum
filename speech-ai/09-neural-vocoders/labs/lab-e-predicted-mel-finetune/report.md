# Lab Report — Speech Module 09, LAB E: Fine-Tuning on Predicted Mels

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: predict the sign and size (nats) of the gain on predicted mels and of the regression on ground-truth mels, for the shortest and the longest fine-tune.
- Section 1: predict whether the output's mel gets closer to, or further from, the predicted mel it was fed.
- Section 2: what is the experimental unit? What does the control rule out?
- Section 2: write the release rule in words. Why must the margin be fixed before the run?
- Section 4: gain, regression and decision for each length, with intervals. Name the length chosen on validation and its result on test.
- Section 5: mel L1 against the input mel and spectral error against the recording move in different directions. Explain, and compare with Lesson 9.7 on Figure 3 of the HiFi-GAN paper.
- Section 6: after tuning on the mismatched extractor, which test would still pass, and which one shows the damage? What happens on the day somebody fixes the extractor?
- Section 7: ship, reject, or keep both checkpoints? What sample size would settle an "inconclusive"?
- Section 8: which parts of this result come from the toy (regression loss, average-like mels)?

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
