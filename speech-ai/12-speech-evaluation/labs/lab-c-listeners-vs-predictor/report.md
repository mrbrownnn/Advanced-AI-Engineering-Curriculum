# Lab Report — Speech Module 12, LAB C: Listening Test vs Pinned UTMOS (toy predictor)

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: for 8 listeners x 25 items, predict the width and the coverage of three intervals: t over 200 ratings, t over 8 listener means, and the listener-and-item bootstrap. Then predict what 40 listeners x 25 items changes.
- Section 1: declare your SRCC threshold. Predict how often the predictor passes in the four cells (wide or close spacing, in or out of domain).
- Section 2: name everything that identifies the predictor: checkpoint or training seed, judge index, sample-rate path.
- Section 4: MOS with both kinds of interval, and the number of excluded assessors. Report the hidden reference before and after screening.
- Section 4: a table of the four cells: SRCC pass rate, share of sets with separated intervals, and gap on the unseen defect.
- Section 5: the hypothesis says "only where". Count the sets that pass outside the claimed region. What does that do to the hypothesis?
- Section 6: which break changes the ranking, and which changes only the level: unseen defect, resampling path, judge index?
- Section 7: look at the five largest predictor-listener gaps in one out-of-domain set. How often do they point to the odd system?
- Section 8: what must you still measure before the real UTMOS may replace a listening test for your systems?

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
