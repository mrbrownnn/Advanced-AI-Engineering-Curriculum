# Lab Report — Speech Module 05, LAB B: Subsampling, Frame Rate, and Feasibility

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: predict the 4x / 8x ratio for T, for one attention score tensor, for peak training memory and for forward time. Say why the last two may differ from the second.
- Section 1: predict the infeasible share at 8x for characters and for the 1024-piece BPE, at normal speed and at 1.3x.
- Section 2: the experimental unit of the WER comparison. What does the interval not cover?
- Section 4: the infeasible share by speaking-rate slice. Compute the highest feasible letter rate with `max_token_rate` and mark it.
- Section 4: WER split into the feasible and the infeasible part of the test set.
- Section 5: WER(8x) - WER(4x) for BPE at 150 and at 600 steps. Did your conclusion survive?
- Section 6: drift against offset: two frames are enough to tell them apart. Which two?
- Section 7: a decision for the team: subsampling, tokenizer, and the manifest check that must pass before training.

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
