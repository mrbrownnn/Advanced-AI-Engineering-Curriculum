# Lab Report — Speech Module 04, LAB B: VQ, RVQ, and FSQ from Scratch

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: derive the encoder gradient of each level's commitment loss, with and without the detach. Is "exactly zero" a prediction or a proof?
- Section 1: predict perplexity / K for the 256-entry VQ and for FSQ 8x6x5 on held-out frames. Which is higher, and why?
- Section 4: perplexity / K, dead entries, RMSE by level count, and commitment gradient per level, for every recipe.
- Section 5: did FSQ use more of its codebook than VQ? Answer for VQ with and without dead-code replacement.
- Section 6: for each break (no replacement, full-latent lookup, far start), which measurement moved first: usage, gradient, or reconstruction?
- Section 6: how much worse is the main loss without the detach? Would you have noticed it on a dashboard?
- Section 7: the detach also changes how much decoder gradient reaches the encoder. How would you separate that from the commitment effect?
- Section 8: bits, lookup dimension and code count differ between VQ and FSQ here. Which difference limits your conclusion most?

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
