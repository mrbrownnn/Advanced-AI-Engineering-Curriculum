# LAB B — Instructor / BREAK Key

Open only after submitting the lab report. This lab has no planted code bug (Lab D has
it). Its BREAK is the set of shifts and counterexamples below.

## Reference run (toy model, seed 7, simulation)

T = 2.505, fitted on 4,500 calibration items from 900 users. Each test set has 7,500 items
from 1,500 users. NLL is clipped at 0.001. Gain = raw minus scaled; positive means scaling
helped. Intervals are 95% over users.

| test set | accuracy | Brier gain | NLL gain (nats) | ECE raw -> scaled | scaled gap (mean q - accuracy) en / xx |
|---|---|---|---|---|---|
| in-distribution | 0.642 | +0.035 [0.031, 0.040] | +0.195 [0.175, 0.214] | 0.175 -> 0.023 | -0.05 / +0.08 |
| prompt | 0.652 | +0.001 [-0.003, 0.006] | +0.042 [0.027, 0.061] | 0.108 -> 0.097 | -0.14 / 0.00 |
| domain | 0.541 | +0.086 [0.082, 0.090] | +0.605 [0.575, 0.631] | 0.321 -> 0.152 | +0.11 / +0.26 |
| language | 0.641 | +0.058 [0.054, 0.062] | +0.393 [0.372, 0.419] | 0.234 -> 0.080 | -0.07 / +0.10 |
| time | 0.568 | +0.059 [0.053, 0.064] | +0.369 [0.342, 0.395] | 0.249 -> 0.064 | +0.02 / +0.17 |
| model_v2 | 0.650 | -0.061 [-0.065, -0.057] | -0.137 [-0.145, -0.128] | 0.038 -> 0.231 | -0.24 / -0.20 |

## Did the hypothesis hold?

Yes. Both proper scores improve in-distribution. The gain vanishes for Brier under the
prompt shift and reverses for the new model. It does **not** shrink under the domain,
language and time shifts: there it grows, because those shifts make the raw model more
overconfident and T > 1 still points the right way. Many learners predict that every shift
hurts. The sign depends on whether the shift adds or removes overconfidence, and that was
chosen in `SHIFTS`. Do not carry these signs over to a real system.

## Expected answers

- **Gain versus calibration.** Under the domain shift the gain is the largest of all, and
  the scaled confidence still has ECE 0.152 and is 0.26 too high for language xx.
- **Equal ECE, different utility.** On model_v2 the self-report has ECE 0.011 and the
  constant forecast has 0.010. Their utilities are -0.110 and -0.300 per item. The constant
  is calibrated but has no sharpness, so it never supports a delivery decision.
- **Subgroups.** In-distribution the overall ECE is 0.023, but en is underconfident by 0.05
  and xx is overconfident by 0.08. One scalar moves both the same way, so it cannot fix both.
- **Self-report.** 696 of 7,500 in-distribution items said "100%" and were wrong, so the
  unclipped NLL is infinite. The clipped value (1.088) depends on the chosen clip.
- **Length.** In-distribution AUROC is 0.717 for the answer probability, 0.635 for the
  sequence sum and 0.662 for the mean. Extra wording adds noise in both, and dividing by
  length also dilutes the one informative token. Here normalization helps ranking and
  hurts Brier (0.230 -> 0.270).
- **AUROC under scaling.** It moved slightly (0.717 -> 0.719). The order of classes inside
  one item is fixed, but the order of items can change, because the top probability depends
  on all logits of the item. With two classes the order of items would not change.
- **Source trace** (limited to what README §05 states): generation outputs can keep
  processed per-step scores and raw logits when requested. `compute_transition_scores`
  gathers the selected-token scores and optionally applies `log_softmax`. Missing steps: an
  event, an aggregation over tokens, labels, and held-out validation. Verify anything else
  at the pinned commit.
- **Trigger.** A good answer refits on every model, prompt or tokenizer change, and also
  monitors a proper score by slice on delayed labels. Mean confidence alone cannot trigger
  on the time shift: the confidences do not move when facts change.

## Limits

T is held fixed in the intervals, so its own fitting error is not included.
