# LAB C — Instructor / BREAK Key

Open only after submitting the lab report. No planted bug in this lab.

## Patchify (reference run)

- Reshape and convolution agree to 1.5e-6 or better. Flattening with the channel last has the same shape and differs by about 5.
- Silent cases for a 224 px, P 16 model: with interpolation on, 225, 230 and 239 px all use the trained table unchanged
  and drop 0.9%, 5.1% and 12.2% of the pixels. 240 px is the first size that changes the table. `timm` raises for all of them.

## Serving a 56 px encoder at other sizes (200 scenes)

| Pooled cosine to native | 32 | 40 | 48 | 57 | 60 | 64 | 72 | 80 | 96 | 112 |
|---|---|---|---|---|---|---|---|---|---|---|
| toy-clip, bicubic | 0.674 | 0.812 | 0.871 | 0.974 | 0.881 | 0.885 | 0.893 | 0.874 | 0.856 | 0.844 |
| toy-clip, bicubic-aa | 0.671 | 0.811 | 0.871 | 0.974 | 0.881 | 0.883 | 0.890 | 0.871 | 0.853 | 0.840 |
| toy-clip, linear-zoom | 0.626 | 0.799 | 0.864 | 0.974 | 0.881 | 0.875 | 0.882 | 0.861 | 0.844 | 0.828 |
| toy-siglip, bicubic | 0.531 | 0.741 | 0.828 | 0.966 | 0.848 | 0.850 | 0.874 | 0.845 | 0.836 | 0.812 |
| toy-siglip, linear-zoom | 0.441 | 0.742 | 0.814 | 0.966 | 0.848 | 0.830 | 0.857 | 0.815 | 0.810 | 0.786 |
| toy-clip, image resized to 56 | 0.995 | 0.997 | 0.998 | 0.999 | 0.999 | 0.999 | 1.000 | 1.000 | 1.000 | 1.000 |

| Cosine between two kernels | 32 | 40 | 48 | 64 | 80 | 112 |
|---|---|---|---|---|---|---|
| toy-clip: bicubic / bicubic-aa | 0.983 | 0.996 | 0.998 | 0.999 | 1.000 | 1.000 |
| toy-clip: bicubic / linear-zoom | 0.982 | 0.996 | 0.996 | 0.996 | 0.995 | 0.992 |
| toy-siglip: bicubic-aa / linear-zoom | 0.940 | 0.973 | 0.995 | 0.997 | 0.993 | 0.994 |

**Hypothesis: held in part.**

- *Cosine falls below 1*: held at every size other than 56.
- *It decreases with stretch*: the trend holds for shrinking (32 < 40 < 48), and from 72 px upwards. **It is not monotone.** 60 px and
  64 px are worse than 72 px in both encoders.
- *Kernels give measurably different embeddings*: held where the grid changes. The gap between kernels is small (at most 0.06) next to
  the gap to native (0.11 to 0.56). Choosing the kernel does not repair the resolution change.

Why 57 and 60 px are not about interpolation: the grid is still 7 x 7 and the table is unchanged, so all three kernels
give the same embedding. The loss comes from dropped rows and columns. The patches cover the top-left 56 px of the
image, so everything in the scene shifts and grows relative to the grid. At 60 px, 13% of the pixels are gone.

The antialias flag also changes the result when the table grows, because PyTorch uses another cubic curve
(coefficient -0.5 with the flag, -0.75 without). That effect is below 0.002 here. When the table shrinks to 4 x 4 the filter also widens,
and the gap reaches 0.017 (toy-clip) and 0.026 (toy-siglip).

## Wrong tables

| toy-clip at 56 / 112 px | Pooled cosine | Shape top-1 | Cell top-1 |
|---|---|---|---|
| bicubic | 1.000 / 0.844 | 0.995 / 0.740 | 0.925 / 0.860 |
| transposed first | 0.511 / 0.389 | 0.985 / 0.730 | 0.305 / 0.280 |
| CLS not separated | 1.000 / 0.767 | 0.995 / 0.735 | 0.925 / 0.650 |
| no positions | 0.587 / 0.417 | 0.900 / 0.715 | 0.175 / 0.175 |

- Nothing raises. A square grid hides a transpose completely in the shapes.
- **Shape accuracy barely moves** under a transposed table. Only the task that needs positions, the cell, collapses.
  A classification benchmark would pass this bug.
- "CLS not separated" is invisible at the native size, because no resize happens there. Test at a size that changes the grid.

## Expected decision

Shape accuracy falls from 0.995 to 0.740 at 112 px, while resizing the image to 56 px keeps 0.995. For this encoder and task, extra
pixels hurt. Refuse or resize the image, or continue training after the table is resized. Larger input can only pay
when the detail is lost at the native size, and these scenes have no such detail.

Confound to look for in reports: at a larger size the shapes also cover more patches than in training. So this experiment
measures "serve at another size", not the position table alone.
