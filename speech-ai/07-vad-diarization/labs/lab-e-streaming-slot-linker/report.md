# Lab Report — Speech Module 07, LAB E: Streaming Diarization Above the Slot Cap

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: predict DER for 4, 6, and 10 speakers with four slots, and the share of the increase that is confusion.
- Section 1: predict what the linker does to sessions with at most four speakers.
- Section 2: which part of the hypothesis follows from the simulator's reuse rule, and which part could fail?
- Section 4: the component table above and below the cap, with and without the linker, and the count of sessions with unchanged activity.
- Section 4: the naming floor next to the measured confusion. What fills the gap?
- Section 5: explain in one sentence why a relabel-only linker cannot change miss or false alarm. Name the condition that must hold.
- Section 6: without the cannot-link rule, which component moves first, and why?
- Section 7: the linker on short turns: which of its parts fails? Use the `min_new = 0` arm.
- Section 7: write the rule for when the linker is switched on in production, using only signals available without a reference.
- Section 8: what do real embeddings and real slot reuse add that this simulator does not have?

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
