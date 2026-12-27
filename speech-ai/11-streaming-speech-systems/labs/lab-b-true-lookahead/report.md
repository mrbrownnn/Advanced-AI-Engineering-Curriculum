# Lab Report — Speech Module 11, LAB B: Measure an Encoder's True Lookahead

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: for 12 layers, kernel 15 and a 16-frame chunk, predict in frames how far before a chunk end the outputs change with a causal, a chunk-bounded and a symmetric convolution. Show the arithmetic.
- Section 1: predict what happens to the token error rate at chunk 16 for a model trained with chunks of 1 to 8, and at chunk 4 with no left chunk for a model that always saw the full past.
- Section 2: why does the probe perturb everything after the boundary and not only one frame?
- Section 4: a table of measured reach, reach above 1e-3, mask reach and the floor L x (k // 2), for each depth.
- Section 5: where the measured reach is smaller than the mask reach, say which number you would promise to a user, and why.
- Section 5: which clause of the hypothesis failed, if any? Quote the cell.
- Section 6: the planted bug: the gap by position in the chunk, the smallest model that shows it, the root cause in one sentence, and why the lookahead probe cannot see it.
- Section 7: frame errors by position inside the chunk (raw.jsonl of the chunk-size run). What does that pattern say about right context?
- Section 7 (runtime exercise): the chunk and right-context settings of the runtime you use, with their source in its configuration, converted to C, A and A + C/2 in seconds.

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
