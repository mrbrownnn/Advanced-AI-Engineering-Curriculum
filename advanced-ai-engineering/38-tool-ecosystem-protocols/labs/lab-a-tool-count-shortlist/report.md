# Lab Report — Module 38, LAB A: Tool Count, Shortlist Depth, and Description Cost

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Predict recall@7 at N=10 and N=160 for both catalogs. Which catalog falls more?
- Predict which description variant keeps at least half the full rewrite's recall@7 gain at under half its added tokens. (CLM-069 is about success; recall is only a stand-in.)
- State your tolerance for the knee before you look.
- Manifest: model and revision (or "toy chooser, simulation"), seeds, catalog hash, retriever settings.
- Results: table of recall@K by N and catalog; BoR for two (N, K) cells; C_tools for all tools and for K=7.
- Adoption rule: inputs, their source (measured, synthetic, assumed), net value, decision, regressions.
- If you ran a model: where is the knee, and does the loss sit in recall, choice, or arguments?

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
