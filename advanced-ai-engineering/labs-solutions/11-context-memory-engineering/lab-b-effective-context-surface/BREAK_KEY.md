# LAB B — Instructor / BREAK Key

Open only after submitting the lab report. The reader is a simulation; no number here describes a real model.

This lab has no planted bug. Its BREAK is the confounded design.

## Reference results (`run_surface.py`, 40 seeds per cell)

**The hypothesis held only in part.** Interaction of length (1k to 32k) with each factor, on the success-rate scale, 95% interval:

| Factor | reader-a | reader-b |
|---|---|---|
| position 0 to 0.5, lookup, no distractors | -0.03 [-0.12, +0.05] | +0.00 [-0.07, +0.07] |
| 0 to 8 distractors, lookup | -0.00 [-0.04, +0.03] | -0.03 [-0.11, +0.05] |
| 0 to 1 distractor per 1k, lookup | -0.01 [-0.04, +0.02] | **-0.20 [-0.28, -0.14]** |
| lookup to hop, no distractors | +0.02 [-0.01, +0.06] | +0.00 [-0.03, +0.04] |
| lookup to sum, no distractors | -0.01 [-0.04, +0.02] | +0.02 [-0.02, +0.06] |
| position 1.0 to 0, latest, 1 per 1k | **-0.40 [-0.55, -0.23]** | **-0.75 [-0.90, -0.60]** |
| lookup to sum, 1 per 1k | **-0.39 [-0.50, -0.27]** | **-0.43 [-0.53, -0.33]** |
| lookup to latest, 1 per 1k | **-0.22 [-0.35, -0.10]** | **-0.40 [-0.49, -0.31]** |

- With no distractors, or a fixed number of them, no interaction with length was detected. Length matters when
  similar lines grow with it. "Length" alone was the wrong variable for this reader.
- The conclusion "no single number" still holds. At 1 distractor per 1k tokens, reader-a's envelope at 80% is 16,000 for `lookup`,
  32,000 for `hop` and 0 for `sum`. The accepted length is 65,536 for all of them.
- An envelope of 0 can come from too few trials: with n = 40 a cell needs 37 correct for its lower bound to reach 0.80. The odd
  order `hop` above `lookup` is one or two trials at one position, not a finding.
- `no_answer` at 32k with 1 distractor per 1k: reader-a invents a value in 47% of trials, reader-b in 100%.

## Follows from assumptions / does not

The mid-depth dip of reader-a is assumed. So is the rule that `latest` takes the last matching line, which is why distractors
after the evidence hurt it and position 1.0 is safe. The absence of a pure length effect was not planned.

## Confounded design

Short prompts with evidence last, long prompts with evidence first, task `latest`: the apparent length effect is -0.43 (reader-a)
and -0.97 (reader-b). At fixed position 1.0 it is +0.00 and +0.03. The refuting cells are (32000, 1.0) and (1000, 1.0).

## History of the simulator settings

The first settings (noise 0.20 and 0.26, mid penalty 0.35) made both readers fail a plain lookup at 1,000 tokens, so every envelope with
evidence was 0. They were changed once, by the rule that a plain lookup without distractors must work at 1,000 tokens, and the density level was
added at the same time. The pure length interactions were null after the change and were kept that way.
