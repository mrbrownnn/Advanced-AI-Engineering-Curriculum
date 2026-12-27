# Lab Report — Speech Module 10, LAB A: Token Contracts, Pass Counts and Context Budgets

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: before you compute anything, rank `valle_g1`, `valle_g4`, `cosyvoice2`, `tadicodec` and `vibevoice` by AR steps for 10 s of audio. Then predict the error band of the fitted cost model on held-out workloads, and the error when you reuse one model's cost for another.
- Section 2: which part of the timing design protects you from load that drifts during the run?
- Section 4: the contract table (AR, NAR, last context, bit rate) for one short and one long target with 3 s and 10 s prompts.
- Section 4: for each toy model, the error range of the own fit, of the constant ms/step rule, and of the borrowed cost.
- Section 5: on which workloads does the constant ms/step rule fail most, and in which direction? Explain it from the context term.
- Section 6: compare "small" with "small+diffusion head" at equal step counts. What would a report that lists only AR steps have concluded?
- Section 7: probe first and run all workloads afterwards, then compare the error range with the interleaved design.
- Section 8: which costs of a real system does this lab leave out (prefill, NAR passes, codec decoder, batching)?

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
