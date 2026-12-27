# Lab Report — Speech Module 13, LAB D: Tool Calls Under Disfluency and Speculation

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: predict stale bookings per 500 booking turns, and median time to the answer, for "preemptive", "cancel" and "confirmed". Will any of them reach zero?
- Section 1: predict which category of utterance produces the stale bookings that remain on confirmed turns.
- Section 2: at which moment does the booking become real in your own tool? Which value of `effect_at` is closest?
- Section 4: the policy table: stale bookings by category, pass@1, first response, answer, early calls, overlap, q, f, waste.
- Section 5: predicted against measured saving for each head start. Name the assumption that fails for the short ones, and the one that fails for the long ones.
- Section 6: for one stale booking, paste the event log and mark the moment at which it became unavoidable.
- Section 7: mute, or listen and cancel? State the property of the tool that decides, and the policy you would ship for a tool that books at once.
- Section 7: a dashboard shows that the filler halved latency. Which column shows what it really did?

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
