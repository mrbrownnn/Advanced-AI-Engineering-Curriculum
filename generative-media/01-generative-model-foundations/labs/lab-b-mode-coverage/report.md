# Lab Report — Generative Media Module 01, LAB B: Mode Coverage, GAN vs VAE on a 2-D Mixture

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: predict covered modes and off-manifold share for the GAN and the VAE, per seed. Say which one FID will prefer.
- Section 2: the evaluation protocol: sample count, reference set, noise seed, and why the noise is fixed.
- Section 4: coverage and off-manifold share over training steps, for every seed.
- Section 5: would your conclusion about the VAE be the same at step 2000?
- Section 6: the planted bug: the measurement that exposed it, the expected and observed values, the root cause in one sentence, and which scores it changed most.
- Section 6: one pair of samplers that FID ranks the wrong way, with the mean and covariance of each.
- Section 7: rewrite the release gate of Incident GM1.1 so that it would have caught your pair.
- Section 8: covered modes needs 5% of ALL samples near a mode. How can a model with much stray mass fail it without missing a mode?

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
