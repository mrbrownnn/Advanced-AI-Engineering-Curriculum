# LAB B — Instructor / BREAK Key

Open only after submitting the lab report. No planted bug in this lab.

## Policies (reference run, 96 line/bar pairs, S 336, P 14)

| Page (h x w) | Policy | Kept | Distortion | Found: top / middle / bottom | False alarms |
|---|---|---|---|---|---|
| tall screenshot 2340 x 1080 | crop | 0.46 | 1.00 | 0.00 / 1.00 / 0.00 | 0.00 |
| | pad | 1.00 | 1.00 | 0.75 / 0.62 / 0.88 | 0.12 |
| | squash | 1.00 | 2.17 | 1.00 / 0.75 / 1.00 | 0.17 |
| receipt 2700 x 800 | crop | 0.30 | 1.00 | 0.00 / 1.00 / 0.00 | 0.00 |
| | pad | 1.00 | 1.00 | 0.88 / 0.50 / 0.62 | 0.04 |
| | squash | 1.00 | 3.38 | 1.00 / 1.00 / 1.00 | 0.04 |
| wide screenshot 1080 x 2340 | crop | 0.46 | 1.00 | 1.00 / 1.00 / 1.00 | 0.08 |
| | pad | 1.00 | 1.00 | 0.75 / 0.75 / 0.88 | 0.08 |
| | squash | 1.00 | 2.17 | 1.00 / 0.88 / 1.00 | 0.00 |
| photo 1512 x 2016 | crop | 0.75 | 1.00 | 1.00 / 0.88 / 1.00 | 0.17 |
| | pad | 1.00 | 1.00 | 1.00 / 0.62 / 1.00 | 0.00 |
| | squash | 1.00 | 1.33 | 1.00 / 0.88 / 1.00 | 0.17 |

Each place cell has 8 lines, so a difference of one or two lines means nothing.

| Kept text, glyph height in patches | below 0.15 | 0.15-0.25 | 0.25-0.4 | 0.4-0.7 |
|---|---|---|---|---|
| pad | 0.22 (n 18) | 0.77 (n 30) | 0.96 (n 24) | 1.00 (n 24) |
| squash | 0.83 (n 12) | 0.94 (n 18) | 0.96 (n 24) | 1.00 (n 24) |

**Hypothesis: held in part.**

- *Crop removes the largest share on extreme aspect ratios*: held, but by arithmetic. Pad and squash remove nothing.
- *Pad keeps content but drops small text*: held. Below 0.15 of a patch the probe finds 22% of the lines.
- *The formula predicts the removed region exactly*: **nearly.** Edges land within 0.02 encoder px when 1080 x 2340 goes to
  336, because 728 is a whole number. For 1711 x 803 and 640 x 427 they are off by up to 0.68 px. The library
  rounds the long side down, and it rounds the crop offset. Pixels up to about 0.3 encoder px outside the box also
  leak in through the filter. So "exact" means "within one encoder pixel".

Two things that the found rate hides:

- On the wide screenshot, crop scores 1.00 and still cuts both ends off every line. Presence is not legibility.
- Patches of glyph HEIGHT do not describe squash well. On a tall page the glyph keeps its width, so the probe finds 83%
  of the lines below 0.15 of a patch, against 22% under pad at the same height.

The probe was repaired once after its first run. It had been trained without bar ends and without fill borders,
and it called nearly every bar "text" (false alarms up to 1.00). Only the false-alarm column showed that.

## Breaks (reference run)

Stripes at 6x (contrast as standard deviation in levels):

| Source period | Predicted alias period | No filter | Antialiased (both backends) |
|---|---|---|---|
| 5 px | 5 output px | 71.8 | 0.0 |
| 6.5 px | 13 output px | 72.8 | 0.0 |
| 7 px | 7 output px | 72.4 | 0.8 |
| 24 px | 4 output px (real stripes) | 71.0 | 66.0 |

Without the filter, stripes that should be a gray tone come back at full contrast with a false period.

Text on a tall screenshot under pad (6.96x, 24 pairs):

| Backend | Found | False alarms | Against the 8-bit method: mean / max levels |
|---|---|---|---|
| 8-bit | 0.96 | 0.04 | |
| PyTorch, antialiased | 0.96 | 0.04 | 0.001 / 9 |
| PyTorch, no filter | 1.00 | 0.04 | 0.453 / 218 |

Turning the filter off did **not** lower text presence here. Broken strokes have more contrast, so the probe sees them
even better. A presence probe cannot show that the letters became unreadable. The 218-level difference can.

`toy-clip`, 48 drawn photos of 150 x 240:

| Break | rho | Mean levels | Pooled cosine, mean (min) | Mean patch cosine |
|---|---|---|---|---|
| pad with 0 | 0.43 | 42.9 | 0.955 (0.675) | 0.818 |
| crop shifted by 1 px | 0.79 | 2.2 | 0.968 (0.824) | 0.980 |
| no antialias | 0.87 | 2.6 | 0.997 (0.976) | 0.996 |
| squash instead of crop | 0.89 | 9.2 | 0.793 (0.177) | 0.864 |

- A one-pixel shift and a missing filter change about the same mean level, but the shift moves the pooled vector about ten
  times further from 1. At 56 px, one pixel is 1/8 of a patch. At 336 px and P = 14 it is 1/14, so expect a smaller effect.
- `toy-clip` never saw a border in training, so the pad row compares two unfamiliar inputs.

## Expected answer for the receipt question

Crop is out: a total at the bottom never reaches the encoder. Pad or squash keeps it, and glyph size decides
whether it is readable. The policy must be the one the encoder was trained with. Otherwise use a larger input or tiles.
