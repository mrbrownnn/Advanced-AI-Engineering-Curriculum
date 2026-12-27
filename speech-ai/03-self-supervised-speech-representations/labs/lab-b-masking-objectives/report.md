# Lab Report — Speech Module 03, LAB B: Masking and Objective Calibration

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: predict the masked fraction for the paper's p = 0.065 with M = 10, and for the same number pasted as `mask_prob`.
- Section 1: predict the contrastive loss at random initialization for K = 100, and say whether the vector dimension matters. Give your reason before you run it.
- Section 1: predict the codebook perplexity after training with diversity weight 0 and 0.1.
- Section 4: masked fraction by p, M and T: the mean over utterances and the spread of single utterances. State which one your claim is about.
- Section 5: which random-initialization losses are more than 5% from ln(K+1) or ln(C)? Which assumption behind the estimate fails there?
- Section 6: the three breaks, each with the log line that would have shown it during a real run.
- Section 7: two explanations for a contrastive loss that stays near 4.6, and one measurement that separates them.
- Section 7: low contrastive loss with low perplexity: is the model good? Defend your answer with your numbers.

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
