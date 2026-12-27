# LAB C — Instructor / BREAK Key

Open only after submitting the lab report. No planted bug. Listeners are simulated and the
predictor is a toy. None of these numbers describes UTMOS.

## Intervals (true MOS 3.396, 200 panels per row)

| Panel | t over all ratings: width / coverage | t over listener means | Listener-and-item bootstrap |
|---|---|---|---|
| 8 listeners x 25 items | 0.23 / 0.45 | 0.74 / 0.94 | 0.65 / 0.93 |
| 25 listeners x 8 items | 0.23 / 0.57 | 0.40 / 0.81 | 0.57 / 0.93 |
| 40 listeners x 25 items | 0.10 / 0.38 | 0.30 / 0.87 | 0.37 / 0.94 |

- The t-interval over 200 ratings has the same width for 8 x 25 and 25 x 8. It cannot see the
  structure. With more ratings its coverage falls from 0.45 to 0.38.
- Listener means fix the listener part only. With few items the item effect is missing, and
  the coverage is 0.81.
- The bootstrap is close to 0.95 in all three rows. The sizes depend on the variance
  components in `panel.py`; the order of the methods follows from having two shared effects.

## MUSHRA screening (20 assessors, 12 items, true gap 6, 200 panels)

| Careless | Excluded careless / careful | All: gap, interval above 0 | Screened: gap, interval above 0 | Hidden reference, all / screened |
|---|---|---|---|---|
| 0 | 0 / 0.04 | 6.03, 0.93 | 6.03, 0.94 | 98 / 98 |
| 2 | 2.00 / 0.03 | 5.15, 0.69 | 5.71, 0.83 | 93 / 98 |
| 4 | 4.00 / 0.04 | 5.03, 0.65 | 5.96, 0.81 | 88 / 98 |
| 6 | 6.00 / 0.01 | 4.15, 0.46 | 5.85, 0.71 | 83 / 98 |

Random sliders pull the gap towards 0. Screening restores the gap but not the lost assessors:
14 good ones find it less often than 20. The rule catches everyone here because random sliders
almost always miss the reference. A lazy assessor who always gives 95 passes the reference
rule and is caught only by the mid anchor.

## Hypothesis: half supported, and "only where" is falsified

20 sets per cell, 24 listeners, 12 items, 5 systems, threshold SRCC >= 0.8:

| Cell | SRCC passes | Median SRCC | All intervals separated |
|---|---|---|---|
| wide, in domain | 1.00 | 1.00 | 0.35 |
| wide, one unseen defect | 1.00 | 1.00 | 0.35 |
| close, in domain | 0.70 | 0.90 | 0.00 |
| close, one unseen defect | 0.45 | 0.70 | 0.00 |

- With separated intervals and in-domain systems the predictor passes in 7 of 7 sets.
- Everywhere else it still passes in 56 of 73 sets. So the claimed region is sufficient here
  but not necessary. Overlapping intervals of single systems are a strict criterion: five
  widely spaced systems satisfy it in only 35% of the sets.
- An unseen defect did not break the ranking of widely spaced systems. It did hurt closely
  spaced ones: the predictor overrates the odd system by 0.61 there, while the true spacing is
  0.12 MOS. In the wide cells the average gap is only 0.14, because the toy overrates some
  severities and underrates others.
- A pass in "close" is also partly luck. The listener ranking itself is noisy there.

## The three breaks

| Break | Ranking | Level |
|---|---|---|
| Unseen defect | hurts close systems: 0.70 to 0.45 | +0.61 on the odd system (close) |
| Linear interpolation, no filter | wide with odd system: 1.00 to 0.45; close: 0.70 to 0.75 in domain, 0.45 to 0.30 out of domain | |
| 24 kHz samples passed as 16 kHz | wide: no change; close: 0.70 to 0.45 | mean prediction 3.38 to 2.40 (wide) |
| Judge index | changes the order in 2% (wide, in domain), 29% (wide, out), 56% (close, in), 83% (close, out) of swaps | see `judge_swap_mean_range` in the raw rows |

A wrong sample rate can leave SRCC at 1.00 while the level falls by a whole point. SRCC
alone does not detect it. Pin the path and check the level on a reference clip.

The five largest gaps contain 1.6 to 1.9 items of the odd system on average; chance gives 1.
Listening to the largest gaps helps, but five items do not identify the odd system.
