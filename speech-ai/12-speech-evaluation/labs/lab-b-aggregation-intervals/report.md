# Lab Report — Speech Module 12, LAB B: Aggregation Rules and Paired Intervals

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: system B has 20% fewer errors per word than A but adds 12 invented words to 1.5% of the utterances. For each of the five rules, predict which system looks better.
- Section 1: predict the ratio of speaker to utterance interval width for speaker_sd 0, 0.3 and 0.8 with 40 speakers and about 20 utterances each. Then predict it for about 4 utterances each.
- Section 2: what is the resampling unit, and which assumption about independence does it encode? State replicate count, seed, and percentile convention.
- Section 4: the five aggregates for both systems, with the number of utterances that the filter dropped.
- Section 4: width ratio and coverage per cell. Give the standard error of the coverage.
- Section 5: is there a cell where the speaker interval is not wider? Is there a cell where it is wider and still covers less than 95%? Explain both.
- Section 6: one bad speaker is added. Which intervals change, and which hardly change? Why?
- Section 6: the planted bug: the measurement that exposed it, expected and observed value, root cause in one sentence, and how far the coverage falls.
- Section 7: paired against unpaired: how often does each find a true 10% improvement? What would you change in the test set to find it more often?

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
