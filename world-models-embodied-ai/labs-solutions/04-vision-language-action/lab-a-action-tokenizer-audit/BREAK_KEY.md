# LAB A — Instructor / BREAK Key

Open only after submitting the lab report. All numbers come from the synthetic datasets in
`dataset.py`, 60 training and 30 held-out episodes of `arm_a`.

## Planted bug

`np.digitize` on 256 edges returns 1..256, but the bin centres are indexed 0..254.
`starter/bugged_adapter.py` looks up the centre without subtracting 1, so every action inside
the bounds comes back one bin too high. The clip hides it at the top edge.

| dx, 1 bin = 0.205 mm | Bugged | Fixed |
|---|---|---|
| Mean signed error, values inside the bounds | +1.00 bin | 0.00 bin |
| Largest error, values inside the bounds | 1.50 bins | 0.50 bin |
| Mean absolute error, all values | 0.368 mm | 0.216 mm |
| Median end-point error | 58.3 mm | 61.9 mm |

The end-point error looks slightly *better* with the bug, because its bias happens to offset
part of the clipping loss. A learner who watches only the end point will miss it.
Shortest route: signed error in units of one bin, for unclipped values.
Fix: `index = clip(VOCAB - ids - 1, 0, 254)`. Changing `to_ids` instead would break the IDs
that the weights were trained on, and a test rejects it.

## Hypothesis, part 1: percentile bounds reduce mean error. Held only in part.

| Mean error on dx, mm | B=64 | B=128 | B=256 | B=1024 |
|---|---|---|---|---|
| min/max | 0.740 | 0.334 | 0.185 | 0.054 |
| percentile | 0.368 | 0.266 | 0.215 | 0.177 |

Bin error shrinks with B. Clipping error does not. Percentile bounds win while bins are coarse
or tails are long. With jumps 3 times larger they also win at B=256 (0.551 against 0.646), and
not at B=1024 (0.512 against 0.168). With no jumps the two are almost equal at B=256
(0.110 against 0.114). So the answer depends on the tails, which `dataset.py` assumes.

Percentile bounds clip 2.00% of values, and the largest dx error is 82 mm against 20 mm.
Their median end-point error is 62.9 mm against 5.2 mm for min/max. Bin errors have mixed signs
and mostly cancel along a path. A clipped fast motion is always too short. Here every recorded
jump counts as real motion; if jumps are sensor faults, clipping them is a gain. Look at them.

## Hypothesis, part 2: wrong statistics hurt more than half the bins. Held.

| Case | Median end point | Median turn error |
|---|---|---|
| percentile, B=256 | 62.9 mm | 6.98 deg |
| percentile, B=128 | 63.5 mm | 7.05 deg |
| min/max, B=256 / B=128 | 5.2 / 18.0 mm | 0.72 / 2.66 deg |
| statistics of arm_a_second_site | 287.8 mm | 121.16 deg |
| statistics of arm_b | 593.7 mm | 38.95 deg |
| controller at 3x the rate | 632.8 mm | 72.28 deg |
| 3x the rate, speed kept | 0.0 mm | 0.15 deg |
| base deltas read as hand deltas | 524.4 mm | 65.26 deg |

Wrong statistics were worse in 30 of 30 episodes for both datasets. For `arm_b` this follows
from the setup: 5 Hz deltas are larger. The second site is the fairer test, since only the
operators differ. Two statistics sets that agree closely would not show the effect.

Wrong statistics give a gain (dx 0.74 for the second site, 1.96 for arm_b) and an offset. The
offset (dx 0.75 mm per step) also moves the arm when the policy asks for no motion.
The small turn error with speed kept is expected: three thirds of a mixed-axis turn are not
exactly the full turn.
