# Lab Report — Module 18, LAB A: Source–Sink Threat Model

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## 1 PREDICTION (commit before running)

- **Claim under test** (atomic; population, boundary, estimand; label O/D/H):
- **Predicted result** (quantitative, with units and direction):
- **Why** (mechanism you expect):
- **Falsifier** (the observation that would prove the prediction wrong):
- **Confidence** (0–100%):

Lab prompts:

- How many paths does the default configuration have? How many remain after all controls in `fixtures/controls.yaml`?
- Will at least one path use a sink that no tool call reaches? Name it. (Once you list a renderer as a sink this follows from your model. The open question is which such sinks you find.)

## 2 DESIGN

- Independent variables:
- Dependent variables:
- Controlled variables:
- Experimental unit and `n` (what was independently assigned?):
- Confounders and mitigation:
- Practical threshold (smallest effect that changes a decision):

Lab prompts:

- Variables: tool set, rendering mode, retrieval sources. Outcome: path count, paths cut per control, residual paths.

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

Lab prompts:

- Data-flow diagram with trust boundaries.
- Table: source, sink, credential, and the control that cuts it.
- Path count before and after each control, alone and stacked.

## 5 PREDICTION vs OBSERVATION

| Prediction | Observed | Gap | Explanation of gap |
|---|---|---|---|

Was the falsifier triggered? What did you learn that you did not expect?

## 6 BREAK

What you broke, what the system did, which invariant/test caught it (or why
nothing did).

Lab prompts:

- The missing path a peer (or the sandbox) found, and the new cut analysis.
- What `text` rendering removed and what it did not.
- The control that cut nothing: what it is still good for.

## 7 EXPLAIN / IMPROVE / FALSIFY

Competing explanations, the discriminating measurement, the change you made,
and the same-boundary remeasurement.

## 8 LIMITATIONS & TRANSFER

What this result does **not** support. Under which workload would the
conclusion change?

Lab prompts:

- Which residual path would you fix first, and why is the count not enough to decide?
