# Lab Report — Speech Module 09, LAB B: Mel Contract Diff Harness

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: predict how many of 80 bands differ by more than 1 nat on average for (a) HiFi-GAN against torchaudio style, (b) HiFi-GAN against BigVGAN v2 full band. Show the arithmetic you used.
- Section 1: rank the twelve single-field changes by the damage you expect.
- Section 4: the single-field table. For each field say what catches it: shape, frame count, or only a value diff.
- Section 4: the band-centre table for f_max 8000 against 11,025 at bands 20, 40, 60, 79.
- Section 5: the mean difference and the difference after removing one constant per band. Which mismatches could a per-band offset repair, and which not?
- Section 6: the planted bug: the measurement that exposed it, which callers were hurt and by how many nats, the root cause in one sentence, and why a single-contract test passes.
- Section 7: the tolerance you would put in CI, and the smallest single-field change it would miss on this audio.
- Section 7: which exception or warning did your installed PyTorch give? Fill in the librosa versions you ran yourself.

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
