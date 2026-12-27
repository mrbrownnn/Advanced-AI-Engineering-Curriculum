# Lab Report — Speech Module 12, LAB A: A Versioned WER Harness and Normalizer Sensitivity

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: for each output style (verbatim, written) and each format share (0, 0.25, 1), predict whether the normalizer change is larger than the paired interval of one model-size step. Give the expected size of the change in WER points.
- Section 1: predict the normalized strings and the WER for "it's 5 pm." against "it is five p m", and for "o k" against "OK".
- Section 2: name everything that identifies your metric: normalizer and version, token unit, space rule, empty-reference policy, aggregation rule.
- Section 4: pooled WER, MER and the S/D/I split per normalizer. Give the number of items behind each.
- Section 4: the Hindi slice under four metrics, with the token count before and after normalization.
- Section 5: in which cells was the hypothesis wrong? Which property of the transcripts decides it?
- Section 6: which of the strings, the Hindi slice and the silent clips would have passed unnoticed in a report that shows only pooled WER?
- Section 7: write the one-line metric declaration you would require in a release report.
- Section 8: which results follow from the simulated output styles? What would you measure on a real model to replace them?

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
