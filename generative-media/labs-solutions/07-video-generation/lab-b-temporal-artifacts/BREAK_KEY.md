# LAB B — Instructor / BREAK Key

Open only after submitting the lab report. All numbers come from the simulation.

## Planted bug

`starter/bugged_stream.py` drops the wrong number of context frames. A window that starts with
one context latent decodes to `1 + chunk * 4` frames: the first latent of any window gives one
frame, not four. The code skips `(CONTEXT - 1) * CT = 0` frames instead of
`1 + (CONTEXT - 1) * CT = 1`. The slice that follows still takes `chunk * 4` frames, so the
length is right.

97 frames, chunk 3:

| Measurement | Bugged | Fixed |
|---|---|---|
| Frame count | 97 | 97 |
| Static-region frame difference, maximum | 0 | 0 |
| Largest error against the plain decode, moving lane | 0.150 | 0 |
| First wrong frame | 9, the first decode boundary | none |

From frame 9 on, output frame t equals plain frame t - 1 exactly. So one frame is shown twice
at the first boundary, everything later is one frame late, and the last frame is lost. There is
only one hitch, not one per boundary, because every later window has the same shift. The sound
is not early; the picture is late.

Shortest route: compare with `decode(z)` in the lane, find the first bad frame, then compare
with the plain decode shifted by one. The static mask cannot see it: a repeated frame of a
still background is perfect.

## Decode experiment (193 frames, no denoiser)

| Content, chunk | Boundaries | With a step | Mean step at a boundary | Spike ratio |
|---|---|---|---|---|
| passing, 2 | 24 | 20 | 0.0034 | 34 |
| passing, 3 | 16 | 14 | 0.0050 | 50 |
| passing, 4 | 12 | 11 | 0.0065 | 65 |
| passing, 8 | 6 | 6 | 0.0066 | 66 |
| passing, 16 | 3 | 1 | 0.0023 | 23 |
| still, any | 3 to 24 | 0 | 0 | 0 |

**Hypothesis, first half: held where a step exists.** No step ever falls outside the computed
boundaries. That part is built into the toy autoencoder. Three things are not obvious:

- A boundary needs a change of content between chunks. With still content there is no spike at
  all, so a static test clip would pass a decoder that pulses.
- Chunk 16 covers 64 frames, the period of the moving square. Neighbouring chunks then have
  nearly the same mean, and most boundaries are clean. Fewer spikes here is luck of the content.
- The size of the ratio depends on the floor (0.0001), because the rest of the curve is zero.
  Report the step as well. Tiles of 8 latent columns give a column ratio of about 12 to 15 and no
  temporal spike by themselves.

## Extension experiment (48 seeds, flicker 0.004, brightness x 1000, no cross-fade)

| Path, fo | b | sigma | Mean drift, 25 calls (extrapolated) | sd, 25 calls (extrapolated) | Growth ratio |
|---|---|---|---|---|---|
| none, 1 | 0.05 | 4.17 | 0.2 (1.2) | 19.7 (20.4) | not meaningful |
| none, 9 | -0.01 | 1.40 | -1.0 (-0.2) | 7.6 (6.9) | not meaningful |
| 8bit, 1 | -1.91 | 4.17 | -46.8 (-45.8) | 19.7 (20.4) | 2.07 |
| 8bit, 9 | -1.97 | 1.40 | -48.1 (-47.3) | 7.6 (6.9) | 2.04 |
| 8bit, 17 | -1.87 | 0.96 | -47.0 (-45.0) | 5.1 (4.7) | 2.08 |
| low_contrast, 1 | 6.50 | 4.52 | 95.2 (155.9) | 8.8 (22.1) | 1.27 |
| low_contrast, 9 | 6.50 | 2.55 | 95.6 (155.9) | 3.0 (12.5) | 1.28 |

**Hypothesis, second half: held for one path and failed for another.**

- 8-bit truncation loses half a step of 1/255 on average, 0.00196 per pass. Nothing pushes
  back, so the bias adds up linearly and the lesson's model extrapolates well.
- Lost contrast pulls every pass toward mid-grey. Each pass removes a tenth of the distance that
  is left, so drift settles near 0.1. The linear model fitted on 12 calls overshoots by about
  60 %. It also gets the spread wrong, because errors shrink instead of adding up.
- With a clean path there is no bias, only a random walk. "Mostly linear" is a statement about
  the bias of the path, not about extension in general.

Other expected answers:

- Overlap changes sigma, not b. The level is estimated from fo frames, so sigma is close to
  0.004 / sqrt(fo): 4.0, 1.33, 0.97. A systematic error does not average out.
- The spike ratio stays between about 0.8 and 1.6 in every extension run, even with 0.1 of drift.
  A frame-difference monitor misses drift completely. Track the level per call.
- The cross-fade leaves the drift unchanged (for example -48.1 and -47.8). It hides the step only.
- At fo = 1 and 12 calls, the 8-bit bias is about 21 and the random part is about 14. Bias wins only
  after a few boundaries, as Lesson GM7.3 says. At fo = 9 the bias is larger from the first boundary.

## Localisation

`frames=153, fc=45, fo=9` puts extension boundaries at 45, 81 and 117. All three are also
boundaries of 3-latent chunks. Alignment cannot separate them. `vae_only` can: there is no
extension in it. A solution that looks for spikes in the full output fails on that case, on the
cross-fade case, and when strong flicker covers the chunk steps.
