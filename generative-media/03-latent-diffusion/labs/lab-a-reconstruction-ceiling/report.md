# Lab Report — Generative Media Module 03, LAB A: VAE Reconstruction Ceiling

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: rank photo, text, face, and texture by crop PSNR, with a guess in dB. For the worst one, predict whether a better latent exists.
- Section 2: choose `--need-db`, the crop PSNR you call usable, before you run. Say why.
- Section 4: full-image and crop PSNR by content type and size. For which type does the full-image score hide the most?
- Section 4: the diagnosis counts, and the result of the control. What would the diagnosis be worth if the control had failed?
- Section 5: does drawing the scene twice as large rescue the small text? Explain what you see.
- Section 6: a table of contract break, visible symptom, and the number that identifies it (level, contrast, seam error, non-finite share).
- Section 6: the planted bug: the measurement that exposed it, the root cause in one sentence, and why the round-trip test could not see it.
- Section 7: a failed latent search is evidence, not proof. Name one further measurement that would separate a decoder limit from a weak search.
- Section 8: which of these numbers would you expect to change with a real VAE trained with perceptual and adversarial losses?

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
