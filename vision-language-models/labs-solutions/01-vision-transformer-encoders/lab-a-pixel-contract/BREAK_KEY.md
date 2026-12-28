# LAB A — Instructor / BREAK Key

Open only after submitting the lab report.

## Planted bug

In `starter/bugged_levels.py`, `np.abs(cand - gold)` subtracts two `uint8` arrays. A negative
difference wraps around: 100 - 101 is 255, and `abs` cannot repair it. The fix is to widen the
type before the subtraction (`int16`).

Shortest route: the `max` column says 255 levels, but the learner's own `tensor_diff` reports
`delta_max` 0.015, which is one level (1 / 255 / 0.2686 = 0.0146). Swapping the arguments also
changes the mean. `rho` is correct, because a wrapped value is still above zero.

| 450 x 600 source, squash | Bugged mean / max | Fixed mean / max |
|---|---|---|
| one smooth image, 56 px | 3.19 / 255 | 0.027 to 0.037 / 1 |
| one grainy image, 336 px | 23.9 / 255 | about 0.19 / at most 5 |

With the bug, every image fails torchvision's bounds, and the learner would report that the two
backends are not interchangeable at all.

## Resize backends (reference run, repaired)

| Images | 56 px | 224 px | 336 px | 672 px |
|---|---|---|---|---|
| smooth: mean / max levels | 0.037 / 1 | 0.046 / 1 | 0.040 / 1 | 0.024 / 1 |
| grainy (noise 25) | 0.074 / 1 | 0.150 / 1 | 0.188 / 5 | 0.215 / 9 |
| 0/255 checker, 3 px cells | 0.080 / 1 | 0.143 / 1 | 3.708 / 15 | 3.256 / 18 |

- No pair is bit-identical, so the falsifier for the resize step did not fire.
- Smooth and grainy images stay inside the bounds. **The checker does not**: its mean is above 0.5 at 336 and
  672 px, and its maximum is 18 at 672 px. The 8-bit method clips and rounds after the first pass. The float
  method keeps the overshoot of the kernel until the end. Hard black-and-white edges make that overshoot large.
  Checked with a float two-pass resize: clipping between the passes reproduces 3.256 / 18 at 672 px. Without
  that clip the difference is 0.001 / 1. The published bounds hold for torchvision's own test images, not for every image.
- The 8-bit side is a NumPy port, so these are not measurements of a Pillow release.

## Faults (reference run, 24 uploads)

| Fault | Stats alarm | Range alarm (toy-clip / toy-siglip) | Pooled cosine, toy-clip | toy-siglip |
|---|---|---|---|---|
| normalized twice | all | all / all but one gray scan | 0.572 to 0.997 | 0.266 to 0.959 |
| no /255 | all | all / all | -0.354 to 0.989 | -0.129 to 0.256 |
| other encoder's constants | all | none / all but three gray scans | 0.883 to 0.995 | 0.139 to 0.979 |
| BGR | all colour images; gray scans are untouched | none | 0.396 to 0.974 | 0.257 to 0.987 |
| EXIF ignored | **none** | none | 0.206 to 0.958 | 0.263 to 0.876 |
| tRNS ignored | **all** (shift 3.5 / 1.8) | none | 0.914 to 0.983 | 0.734 to 0.899 |
| alpha over black | all | none | 0.809 to 0.983 | 0.649 to 0.899 |
| torch resize | none | none | 1.000 | 1.000 |

**Hypothesis: held in part.**

- *Value faults shift statistics and lower the cosine on every image*: true for normalized twice, no /255 and wrong
  constants. **False for BGR on gray scans**: the three channels are equal, so the tensor is bit-identical.
- *Orientation leaves statistics nearly unchanged*: held. The shift prints as 0.000, `rho` is about 0.96.
- *`tRNS` leaves statistics nearly unchanged*: **did not hold.** The transparent background turns from white to
  black, so the channel means move by 3.5 (toy-clip) and 1.8 (toy-siglip) units. It is the largest shift after
  the scale faults. The claim could only hold when few pixels are transparent, or when the hidden colour is close to
  the background colour.
- The embedding is a poor alarm for `tRNS` in toy-clip: pooled cosine stays above 0.91 while the mean patch cosine
  falls to 0.41. Pooled values hide what happened to the background patches.

## Expected answers

- Range alarm: CLIP constants on the SigLIP toy leave [-1, 1], so a range check sees them. The reverse mistake
  stays inside the CLIP range and needs statistics.
- White under SigLIP constants is a fixed point: (1 - 0.5) / 0.5 = 1, and once more gives 1. On the logos only 8-9% of
  the elements change after a second normalization. A mostly white scan hides this fault from a mean-based check.
- Statistics here compare a file with its own golden tensor. In production there is no golden twin, so the alarm
  has to use the distribution over many images, and a rare fault is diluted.

`toy-clip` names shape / colour / cell correctly on 0.989 / 1.000 / 0.957 of held-out scenes, `toy-siglip` on
0.866 / 1.000 / 0.958. The encoders were retrained with more steps before this experiment was first run, because
the first `toy-siglip` had learned shapes badly (0.44).
