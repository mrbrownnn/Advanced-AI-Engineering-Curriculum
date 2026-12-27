# Lab Report — Generative Media Module 01, LAB A: VAE Rate, Distortion, and Posterior Collapse

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: predict rate and reconstruction (nats per image) at beta 0.25, 1, and 4 for the MLP decoder. Then predict how many of 16 dimensions stay below 0.01 nats for each decoder at beta 1.
- Section 2: what will you accept as proof that z is ignored? Write it down before you see a number.
- Section 4: the rate-reconstruction table with all seeds, and the per-dimension KL of one run.
- Section 5: at which beta is the ELBO best, and why must the ELBO not be compared through the training loss?
- Section 6: the resample test for each arm. Does the count of low-KL dimensions agree with it?
- Section 7: for the autoregressive decoder, compare the ELBO at beta 1 and beta 4. How much is the code worth?
- Section 8: bpd_bound comes from the ELBO. Is the true value above or below it?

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
