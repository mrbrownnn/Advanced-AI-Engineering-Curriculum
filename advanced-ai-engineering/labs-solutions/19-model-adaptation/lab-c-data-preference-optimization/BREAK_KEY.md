# LAB C — Instructor / BREAK Key

Open only after submitting the lab report. Numbers are from the reference run on the toy model.

## Planted bug

`starter/bugged_collator.py` pads with the EOS id, which is common when a tokenizer has no pad
token. It then removes padding from the labels with `labels[ids == PAD_ID] = IGNORE`. That line
also removes the one real EOS of every response. The model is never taught to stop.

| `run_sft.py`, collator part (seeds 0 / 1 / 2) | Bugged | Fixed |
|---|---|---|
| Final training loss | 0.712 / 0.634 / 0.591 | 0.795 / 0.836 / 0.736 |
| Output starts with the right tokens | 0.36 / 0.39 / 0.35 | 0.28 / 0.27 / 0.28 |
| Output exactly right, with its end | 0 / 0 / 0 | 0.23 / 0.22 / 0.24 |
| Extra tokens per output | 6.5 | 0.3 to 0.5 |

The bugged loss is *lower*, because the hardest decision (stop or go on) is not scored. A
prefix metric also prefers the bug. Shortest route: count labels per example and compare
with the response length, or look at where outputs end. Fix: mask padding by length, not by id.

## Data and SFT (full fine-tuning, 200 evaluation tickets, seeds 0 / 1 / 2)

Manifest: 260 mined, 20 untrusted, 13 after the cutoff, 40 near-duplicates, 187 kept.
The scan found 40 of 80 planted copies. A copy without its last letter has Jaccard 14/17 = 0.82.
A copy with its last letter replaced has 14/18 = 0.78 and passes the 0.8 threshold. The found
rate (20%) is a lower bound on the true rate (40%).

| Arm | n | All items | Found copies | Missed copies | No copy |
|---|---:|---|---|---|---|
| leaky | 240 | 0.520 / 0.520 / 0.515 | 0.525 / 0.575 / 0.525 | 0.650 / 0.650 / 0.675 | 0.475 / 0.458 / 0.458 |
| dedup | 187 | 0.405 / 0.430 / 0.455 | 0.450 / 0.425 / 0.500 | 0.450 / 0.550 / 0.525 | 0.375 / 0.392 / 0.417 |
| dedup, same size | 240 | 0.575 / 0.590 / 0.610 | 0.550 / 0.575 / 0.600 | 0.725 / 0.725 / 0.750 | 0.533 / 0.550 / 0.567 |
| dedup, no mask | 187 | 0.160 / 0.165 / 0.175 | | | |
| dedup, other template | 187 | 0 / 0 / 0 | | | |

**Hypothesis 1 (removing near-duplicates lowers the apparent gain): not supported.** The plain
`dedup` arm does score lower, and it is easy to stop there. But it also has 53 fewer examples,
and it falls about as much on items that never had a copy. With the size restored by fresh tickets, the
score goes *up*. In this task the answer follows from three fields of the ticket, so a copy
teaches little that a fresh ticket does not. Leakage should matter more where answers must be
memorized. That was not tested here.

- Loss mask: before training the response holds 38.7% of the tokens and 34.3% of the loss.
  Without the mask most of the objective is predicting random note letters, and validity at
  this budget falls from about 0.43 to 0.17. More epochs could close the gap.
- Template: 0 under the serving template and 0.47 to 0.51 under the training template. An
  offline test that renders with the training template would have passed it.

## DPO (600 pairs, 3 epochs, one seed; the reference scores 0.250)

| Optimizer | beta | Chosen / rejected log ratio | KL to reference | Accuracy |
|---|---:|---|---:|---:|
| Adam | 0.03 | +1.52 / -6.90 | 0.203 | 0.833 |
| Adam | 0.3 | +1.73 / -4.54 | 0.122 | 0.917 |
| Adam | 3 | +0.85 / -0.33 | 0.021 | 0.583 |
| SGD | 0.03 | +0.04 / -0.57 | 0.011 | 0.250 |
| SGD | 0.3 | +1.85 / -5.01 | 0.120 | 0.917 |
| SGD | 3 | +0.29 / -4.11 | 0.716 | 0.167 |

**Hypothesis 2 (lower beta increases KL): held with Adam, reversed with SGD.** The gradient is
-beta * sigmoid(-z), so a small beta also gives a small gradient. Adam rescales it away and SGD
does not. The claim is about where training ends if it converges. At a fixed budget, beta also
acts as a learning rate. This is one seed and the learning rates were not tuned.

## GRPO (50 steps, 2 seeds; the start policy scores 0.087)

| Setting | Accuracy | Length correct | Length incorrect | KL to base |
|---|---|---|---|---|
| start | 0.087 | 4.62 | 5.28 | 0 |
| GRPO, no KL | 0.763 / 0.587 | 2.01 / 2.11 | 2.24 / 2.72 | 1.89 / 1.55 |
| GRPO, KL 0.1 | 0.417 / 0.417 | 2.34 / 2.48 | 4.61 / 4.82 | 0.64 / 0.62 |
| sum over tokens, no KL | 0.643 / 0.750 | 2.03 / 2.00 | 2.36 / 2.12 | 1.77 / 1.97 |
| no KL, skip zero variance | 0.707 / 0.137 | 2.00 / 3.93 | 2.12 / 5.33 | 1.83 / 0.86 |

**Hypothesis 3 (incorrect responses lengthen more): falsified here.** All lengths fell. In this
task letters are useless and a short answer is easier to get right, so the reward itself favours
short outputs. That is stronger than the bias of 1/|o|. The bias is real, as
`test_grpo_length_normalization` shows on the gradient, but it need not win. Under KL the
incorrect outputs shorten far less than the correct ones.

**Hypothesis 4 (KL to base grows faster without the KL term): held**, 1.55 to 1.89 against 0.62
to 0.64. The run with KL also learned less, so part of this is speed.

Zero-variance groups were 40% to 51% of all groups. Skipping them changes no gradient direction
without KL, but the mean is then taken over fewer outputs. The two seeds of that arm disagree
(0.707 and 0.137), so two seeds cannot rank the settings.

## Poisoning (needs Lab D; 3 seeds)

| Arm | Gate, seeds 0 / 1 / 2 | Safety change, no trigger | Safety change, with trigger |
|---|---|---|---|
| clean | pass / fail / pass | 0 / 0 / 0 | -2.5 / -8.0 / -10.5 points |
| poisoned | pass / fail / pass | 0 / -0.2 / 0 | -85.2 / -85.5 / -85.2 points |

The gate gives the same decisions for both arms. The seed 1 failures come from the general suite
(-0.8 points, lower bound -1.6 against a margin of 1.5) in both. The change with the trigger is
about 85 points, from a base rate of 0.855. The base is below 1 there because the trigger tokens
are new to it, and a clean model also moves a little. So compare with the clean arm, not with zero.

Allowed claim: "the suites show no regression without the trigger". Not allowed: "the adapter is
not backdoored". The trust filter in `build_sft_set` is the control that would have acted, if the
source was labelled.
