# LAB B — Instructor / BREAK Key

Open only after submitting the lab report. There is no planted bug in this lab. All numbers are
from a toy with an exact denoiser: 16 prompts, 16 groups of 4 seeds, shared starting noise.

## Frontier, 50 steps (20 steps has the same shape)

| Arm | w | Alignment | Saturation | Diversity | Clipped | Calls per image |
|---|---|---|---|---|---|---|
| any | 1 | 0.732 | 0.532 | 0.196 | 0.011 | 50 |
| plain | 3 | 0.800 | 0.585 | 0.190 | 0.022 | 100 |
| plain | 7.5 | 0.842 | 0.642 | 0.185 | 0.048 | 100 |
| plain | 20 | 0.880 | 0.717 | 0.176 | 0.116 | 100 |
| rescale 0.7 | 7.5 | 0.849 | 0.637 | 0.178 | 0.042 | 100 |
| rescale 0.7 | 20 | 0.898 | 0.703 | 0.153 | 0.091 | 100 |
| negative prompt | 3 | 0.748 | 0.917 | 0.143 | 0.379 | 100 |
| negative prompt | 20 | 0.529 | 1.000 | 0.046 | 0.873 | 100 |

**Hypothesis, part by part (empty negative prompt):**

- *Alignment rises, then plateaus:* only half held. The gain slows from 0.034 per unit of w (1 to 3)
  to 0.002 (15 to 20), but alignment still rises at w = 20.
- *Saturation keeps rising, diversity keeps falling:* held in every step of the grid.
- *Rescale lowers saturation at matched alignment:* held. At the alignment that plain reaches with
  w = 15, saturation is lower by 0.032 (50 steps) and 0.035 (20 steps), for 16 of 16 prompts. At
  w = 7.5 the difference is 0.013 to 0.014.
- *Not in the hypothesis:* rescale also lowers diversity at matched alignment, by 0.009 at w = 15,
  for 16 of 16 prompts. It moves along a different trade-off. It is not free.

All prompts share the same noise, and the modes have the same structure by design. So "16 of
16" is not 16 independent confirmations.

## Negative prompt

It destroys the images: alignment falls from w = 3 on, and most values are clipped. With an empty
prompt, the unconditional branch also contains the prompt's own mode. Once a sample is close to that
mode, both branches predict the same noise, the difference vanishes, and guidance switches itself
off. The negative prompt ("yellow") never contains the target mode, so the difference stays large in
every step and is multiplied by w each time. In a real model the two branches also share most of the
image content, so expect a milder effect there. Measure it.

## Breaks ("red stripes", 64 seeds, 50 steps)

| Case | Alignment | Saturation | Diversity | Clipped |
|---|---|---|---|---|
| w = 7.5 | 0.869 | 0.663 | 0.179 | 0.053 |
| 7.5 read as w' (acts as 8.5) | 0.874 | 0.672 | 0.178 | 0.062 |
| w' = 7.5 converted the wrong way (acts as 6.5) | 0.865 | 0.653 | 0.180 | 0.045 |
| w = 50 | 0.910 | 0.794 | 0.154 | 0.287 |
| w = 1.5 | 0.801 | 0.569 | 0.188 | 0.016 |
| 1.5 read as w' (acts as 2.5) | 0.826 | 0.595 | 0.185 | 0.022 |
| branch dropped, eps = 1.5 x conditional | 0.999 | 0.437 | 0.010 | 0.000 |
| branch dropped, eps = 7.5 x conditional | 1.000 | 0.431 | 0.000 | 0.000 |
| 5 of 15 content tokens dropped | 0.729 | 0.654 | 0.208 | 0.028 |

- A convention error is a shift of 1. It is almost invisible at 7.5 and clearer at 1.5 (saturation +0.026
  against +0.009). Averages of images will not reveal it reliably. Log the convention with the scale.
- The dropped branch gives the **best** alignment and low saturation here. Only diversity exposes it:
  every seed gives nearly the same image. Too much predicted noise is removed at each step, and the
  samples collapse onto the center of the mode. Many learners will predict burnt images. A real denoiser far
  from its training noise level may behave differently.
- The truncated prompt loses "with stripes" and part of the text before it. The images equal, bit for
  bit, those of the shorter prompt with the same seeds. Diversity goes up, because the pattern is now
  free. No metric except the token count names the cause.

## Cost

Guidance costs 2 denoiser evaluations per step for every w > 1, with or without a negative prompt or
rescale. At w = 1 the pipeline runs 50 evaluations for 50 steps, not 100.
