# Lab Report — Speech Module 09, LAB D: RTF and First-Audio Delay

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: for C = 8 and L = 2, predict the floor in ms, and first-audio p50 for the small and the huge time-domain model.
- Section 1: how large must RTF be before compute, not waiting, is half of the first-audio delay? Write the inequality first.
- Section 2: what does your first-audio number leave out (queueing, network, acoustic model, audio device)?
- Section 3: CPU model, threads, precision, PyTorch version, and what else was running.
- Section 4: RTF p50 and p95 per model, RTF against utterance length, and first-audio p50/p95 per chunk and lookahead. State the quantile convention.
- Section 5: the rank correlation of first audio with offline RTF, over all cells and at fixed C and L. Why do the two differ? Which one answers the hypothesis?
- Section 6: RTF with and without the first call. The edge-error table, and the lookahead each network needs.
- Section 7: choose C, L and left context for a 150 ms first-audio target. What do you give up compared with the runner-up?
- Section 7: small playback gaps appear even at a very low RTF, because playback starts with an empty buffer. How much start-up buffer removes them, and what does it cost?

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
