# Lab Report — Module 08, LAB E: Total-Length Rule Under Short and Mixed-Script Text

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: for a 5 s prompt with a 40-byte transcript, compute by hand the generated frames for "Yes.", "OK", and a three-character Chinese reply.
- Section 1: predict the direction of the error for an English prompt with Chinese text, and for the reverse.
- Section 2: which numbers in this lab are exact, and which are assumptions about speech?
- Section 4: the ratio to natural length per case and per rule, and the mean error per slice.
- Section 5: does the hypothesis hold? Which assumed number could reverse the cross-script part?
- Section 6: the four breaks. For the second one, compare the size of the error before and after.
- Section 7: your production rule, its constants and how you would measure them, and the alarm for a request that it cannot size.
- Section 8: what must be measured on real audio before you can say "sounds drawn out"?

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
