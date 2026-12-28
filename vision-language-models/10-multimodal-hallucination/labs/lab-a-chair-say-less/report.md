# Lab Report — Vision-Language Module 10, LAB A: CHAIR from Scratch and the Say-Less Control

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: predict the change of CHAIR_s and of mentions per caption for the brief prompt, raw and at matched mentions.
- Section 2: how did you match length? Which other way of matching could give another answer?
- Section 4: one table with CHAIR_i, CHAIR_s and mentions per caption for every setting. Never one of them alone.
- Section 4: the raw and the matched gap with their intervals.
- Section 5: for the token cap, the matched gap is exactly zero. Why could it not be anything else? Why is the brief prompt a real test?
- Section 6: how much do segments-only labels add to CHAIR_s, and is any of that the model's fault?
- Section 6: which number exposed the moved synonym, and which numbers hardly moved?
- Section 7: classify the flags of the detailed captions: true hallucination, synonym error, missing annotation.
- Section 8: which hallucinations can CHAIR not see in these captions? Look at the last two sentences of a caption.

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
