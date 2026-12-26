# Lab Report — Module 37, LAB B: Context-Passing Regimes and Seeded-Fact Recall

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: rank the five regimes by input tokens and by recall. Predict the conflict rate for isolated, shared-log and single-writer.
- Section 4: a two-axis table (input tokens, seeded-fact recall) per regime. Compare measured totals with the Lesson 37.3 formulas and explain any difference.
- Section 4: tokens per call for one run of each regime. Which call pays for the re-reading?
- Section 5: in which settings does the predicted token ranking break, and why? Is the recall ranking really the reverse?
- Section 6: citation verifiability before and after the tool filter.
- Section 7, source trace: a table with repository, commit, file, symbol, regime, static or executed, generalizable YES / NO / PARTIAL. Include: how a second handoff in one turn is treated; what the receiver sees by default; what `remove_all_tools` deletes; what `Agent.as_tool` returns and its default error behaviour; what `output_mode` keeps.
- Section 7: pick a regime for one workload of yours. State the task-value weighting you used; token count alone does not decide it.
- Section 8: where would string recall overstate or understate what a real agent keeps?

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
