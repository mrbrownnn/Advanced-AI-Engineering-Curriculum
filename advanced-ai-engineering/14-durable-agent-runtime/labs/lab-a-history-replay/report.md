# Lab Report — Module 14, LAB A: History, Replay, and Crash Recovery

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Before running: fill a table, revision x detector (`one_restart`, `restart_sweep`, `replay_same`, `replay_moved`), with caught / missed for all eight revisions. Say which single cell you are least sure of.
- State reconstruction proof: what is your acknowledgement contract, and which state is outside the history (name at least two things replay cannot rebuild)?
- Nondeterminism report: for each caught revision, the first divergent history position and the unrecorded value or reordered command behind it.
- For every revision a detector missed, say what that detector would have to vary or retain to catch it.
- Replay corpus: which histories did you keep, and which workflow states (activity pending, timer waiting, completed) do they not cover?
- Recovery-time distribution: what sets the minimum and the maximum? Which of those numbers is a simulation setting?
- BREAK: the burst size, page size and crash point that expose the checkpoint bug, the two values that disagree, and the root cause in one sentence.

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
