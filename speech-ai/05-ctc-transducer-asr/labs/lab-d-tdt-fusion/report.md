# Lab Report — Speech Module 05, LAB D: TDT versus RNN-T Decoding and LM Fusion

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: write the call ratio RNN-T / TDT as a formula in T, U and the mean advance per TDT call. Then predict it for T/U = 2, 4.5 and 13.
- Section 1: predict the end-to-end speed-up when the encoder takes 10 times and 100 times its toy cost.
- Section 1: predict the sign of WER(ILME) - WER(shallow fusion) on the target domain, and on the source domain.
- Section 2: which numbers are counts, which are measured times, and which are simulated?
- Section 4: per slice: calls, mean advance, bound, decoder time ratio, end-to-end ratio, and WER with its interval for both heads.
- Section 4: the lambda x mu grid with S, I, D and term recall, and the control with a token bonus.
- Section 5: is ILME better than shallow fusion? Is it better than the control? State both intervals.
- Section 6: the wrong-head experiment: which adapter would survive a code review, and which metric would expose it?
- Section 7: a decision on each proposal, with the measurement on the real system that could reverse it.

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
