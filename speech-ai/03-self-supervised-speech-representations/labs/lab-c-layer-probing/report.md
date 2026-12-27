# Lab Report — Speech Module 03, LAB C: Layer Probing with a Weighted Sum

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: sketch the per-layer curve you expect for phones and for speakers, state 0 to 6. Name the best and the worst layer for each.
- Section 1: predict the sign and the size of (weighted sum minus last layer) for both tasks.
- Section 2: what is one independent unit here: a frame, an utterance, a probe seed, or a checkpoint? What do your intervals not cover?
- Section 4: per-layer phone error rate and speaker accuracy, the learned weights, and paired intervals over seeds, for both checkpoints.
- Section 5: does the layer with the largest weight have the best single-layer probe? If not, explain why it does not have to.
- Section 6: the budget pair that flips the ranking. Would a reader of your table have noticed if you had not reported the budgets?
- Section 7: the weights before and after layer normalization of the states. Which of the two may be read as layer importance, and with what caution?
- Section 8: what this toy cannot say about HuBERT or WavLM, and the first real measurement you would run.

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
