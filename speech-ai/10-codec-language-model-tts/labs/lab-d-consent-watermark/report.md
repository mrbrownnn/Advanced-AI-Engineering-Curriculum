# Lab Report — Speech Module 10, LAB D: Consent and Watermark Robustness Audit

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: predict which clean slice gives false positives at the default rule, and rank the edits from harmless to fatal. The README hypothesis comes from AudioSeal's table; say whether you expect it to transfer to a correlator that was never trained against edits, and why.
- Section 2: how was the decision threshold chosen, on which clips, and on which other clips was it tested?
- Section 4: false positives per slice with Wilson intervals. What false-positive rate can 0 of 40 rule out?
- Section 4: detection rate and message bits per edit and alpha, for all three rules.
- Section 4: the splice table. List every case that the clip-level rule misses.
- Section 5: which edits were weakest here, and how does that differ from Table 3 in Lesson 10.6? Explain the difference by mechanism.
- Section 6: attribution with 1000 registered IDs. Compare 0 and 2 tolerated bits, and explain the drop in correct answers at 0 bits.
- Section 7: write your consent record. For each field, name the misuse that becomes possible without it.
- Section 7: write the decision rule you would ship, its calibration data, and who may run the detector.
- Section 8: what can a watermark not tell you about a clip that comes back negative?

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
