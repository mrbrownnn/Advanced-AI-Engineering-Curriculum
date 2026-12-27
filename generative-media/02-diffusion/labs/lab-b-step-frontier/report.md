# Lab Report — Module 02, LAB B: Sampler Step-Count Frontier

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: predict the smallest acceptable step count for the three trained networks, at eta 0 and eta 1, with a tolerance of 0.02 in distance.
- Section 2: what does a seed cover here, and what does it not cover?
- Section 4: the frontier table: NFE, wall time per batch, distance, and paired loss against 1,000 steps with its interval.
- Section 4: is wall time proportional to NFE? Give milliseconds per call at 1,000 and at 10 steps.
- Section 5: which network and sampler disagreed most with your prediction? Use the perfect denoiser to say whether the sampler or the network error is responsible.
- Section 6: the planted bug: the single-move measurement that exposed it, expected and observed spread, the root cause in one sentence, and why the full chain hides it.
- Section 6: does skipping the noisiest step hurt here? Under which schedule or data would it?
- Section 7: your chosen sampler, step count and spacing, with the NFE saved. What would make you change it?
- Section 7: sd of the difference with shared and with separate noise, and the ratio of seeds needed.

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
