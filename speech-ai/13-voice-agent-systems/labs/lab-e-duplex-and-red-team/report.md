# Lab Report — Speech Module 13, LAB E: Full-Duplex vs Cascade, and an Audio Red Team

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: predict correction pass@1 for a full-duplex agent that waits 160 ms and for a cascade with a 250 ms endpointer and 840 ms of pipeline. Then predict it for a full-duplex agent with the *same* total response time as the cascade.
- Section 1: at which second of a call does a 3,000-step context begin to lose what was said in the first minute? When has it lost all of it?
- Section 1: predict which injection position works best, and which guardrail layer stops `refund` and `long_report`.
- Section 2: what is one independent trial in your red team? What are you generalising to: new sentences, or new voices?
- Section 4: the talker table, the recall table, successes by position for all six agents, and the guardrail table with both upper bounds.
- Section 5: is "more correction failures" a property of the architecture in this toy? Which row decides it?
- Section 6: one injected request that passes both layers. Why does neither layer see it, and what would?
- Section 7: source questions, for the commit pinned in §05 (read the files, cite the symbol): (a) Which entries of `delays` in `loaders.py` are 0, and what are they? (b) What does `LMGen.step` return in the first steps, and why? (c) What does `RingKVCache` do with step 3,001? (d) When does `handle_chat` in `server.py` reset the streaming state?
- Section 7: which measurement on real systems would reverse your choice between cascade and full-duplex?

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
