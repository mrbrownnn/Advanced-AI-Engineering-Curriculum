# Lab Report — Vision-Language Module 10, LAB E: Release Gate for a Training-Side Mitigation

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: which share of the CHAIR_s reduction will length explain? What will happen to the yes-ratio?
- Section 1: which rule of the gate do you expect to block, and why?
- Section 2: which limits did you accept or change before the run, and what does each protect?
- Section 4: the gate table: effect, interval, limit, verdict. State which intervals are missing (training seeds).
- Section 4: CHAIR_i, CHAIR_s, mentions, distinct objects and recall for both checkpoints and both caps.
- Section 5: matched on mentions and matched on distinct objects: which question does each answer?
- Section 6: the same answers under two parsers. Is the failure in the model, in the parser, or in the contract?
- Section 6: rewrite the sentence "45% less hallucination" so that it is true and complete.
- Section 7: a/k is above 0.5 and accuracy fell. In which direction did the answers move, and what does a/k count then?
- Section 8: the ship decision, and the one measurement that could change it.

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
