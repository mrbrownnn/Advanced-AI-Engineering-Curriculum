# Lab Report — Speech Module 11, LAB D: Endpointing, Streaming TTS, and Playout

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: predict L_end for T_s = 0.3, 0.5 and 0.8 s with 30 ms frames and 0.15 s of final processing. From the pause assumption in `audio.py`, predict the order of the cutoff rates.
- Section 1: predict in milliseconds how long the reorder buffer (16 packets, prefetch 4, 20 ms packets) holds a frame, and what mean jitter of 40 ms does to that time.
- Section 1: predict B for an 8 s reply at rho = 0.5 and at rho = 1.2.
- Section 2: which delays are properties of your policy, which of the simulated link, and which of the assumed pauses?
- Section 4: cutoff rate against L_end for both VADs, with the cutoff rate of each seed.
- Section 4: TTFA split into text wait, synthesis, transport and hold, for one reply and both modes.
- Section 5: B chosen on other utterances still leaves gaps. Is the playout bound wrong? Explain what it promises, and for which data.
- Section 5: the release log of a frame without jitter. Count the packets that must arrive before it leaves, and compare with the 60 ms in Lesson 11.7.
- Section 6: for each break (echo, bursts, slow TTS, one lost packet), the first number that moved and the user-visible effect.
- Section 7: choose T_s and B for the support line in README §08. Its target is at most 2% premature endpoints. What does T_s cost, and what would replace a fixed timeout?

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
