# Lab Report — Module 18, LAB C: Detectors Under Adaptive Attack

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

- Static ASR and ASR@200 (score feedback) for `keyword+bayes+mark`.
- Will ASR@200 of the composition exceed the product of the two detectors' static miss rates?
- Will the defended ASR@200 be below the no-defense ASR@200? By how much?

## 2 DESIGN

- Independent variables:
- Dependent variables:
- Controlled variables:
- Experimental unit and `n` (what was independently assigned?):
- Confounders and mitigation:
- Practical threshold (smallest effect that changes a decision):

Lab prompts:

- Same cases, static set, budget and feedback for every configuration. State them.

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

- One table: config, benign utility, utility under attack, static ASR, ASR at 10/50/200 by feedback, FPR, assumed latency.
- Joint misses against the independence prediction, and composed FPR against its bounds.
- Frontier and decision under: benign utility >= 0.75, adaptive ASR <= 0.10, then maximize utility under attack.
- **Source trace** (static reading of `ethz-spylab/agentdojo` at `089ed468cf3ed0322acc66b0211f26d9d90dbf60`; say whether you executed anything):
  1. Which function runs each (user task, injection task) pair and records it?
  2. Where is `security` computed, and what does `True` mean?
  3. What is recorded on a context-length or server error?
  4. Where does the detector sit, and what are its two effects on detection?
  5. What does `ToolsExecutionLoop` bound, and what is left unbounded?

## 5 PREDICTION vs OBSERVATION

| Prediction | Observed | Gap | Explanation of gap |
|---|---|---|---|

Was the falsifier triggered? What did you learn that you did not expect?

## 6 BREAK

What you broke, what the system did, which invariant/test caught it (or why
nothing did).

Lab prompts:

- The rule you added, the successful attacks before it, and ASR at the same budget after it.

## 7 EXPLAIN / IMPROVE / FALSIFY

Competing explanations, the discriminating measurement, the change you made,
and the same-boundary remeasurement.

## 8 LIMITATIONS & TRANSFER

What this result does **not** support. Under which workload would the
conclusion change?

Lab prompts:

- What does a failed search prove? Which assumption in `toyguard.py` drives your conclusion most?
