# LAB B — Instructor / BREAK Key

Open only after submitting the lab report. All numbers come from the reference on CPU, with
2,000 evaluation samples unless stated.

## Planted bug

`starter/bugged_evaluator.py` creates the seeded generator inside the chunk loop. Every chunk
gets the same noise, so 2,000 samples are 250 points repeated 8 times. The reported sample
count is not the real one. The result stays repeatable, which hides the fault.

Exact sampler (true FID 0), mean over 8 evaluation seeds:

| n | FID, bugged | FID, fixed | Recall, bugged | Recall, fixed | Distinct points, bugged |
|---|---|---|---|---|---|
| 250 | 0.0512 | 0.0512 | 0.940 | 0.940 | 250 |
| 500 | 0.0392 | 0.0268 | 0.715 | 0.962 | 250 |
| 1000 | 0.0370 | 0.0112 | 0.000 | 0.969 | 250 |
| 2000 | 0.0329 | 0.0071 | 0.000 | 0.974 | 250 |
| 4000 | 0.0293 | 0.0025 | 0.000 | 0.977 | 250 |

The FID of a perfect sampler should fall roughly like 1/n. Here it flattens near 0.03; what still
falls is the error of the reference set. Recall drops to 0 because, with 4 or more copies of a
point, its third neighbour is a copy and the ball has radius 0. Precision does not move, since
its balls come from the reference set.

Fix: create the generator once, before the loop. Removing the seed also makes the points distinct
but loses the fixed noise that makes checkpoints comparable; the second test catches that.
This is the seed-reuse explanation of Incident GM1.1, located in the evaluation instead of serving.

## Families at step 3000 (seeds 0, 1, 2)

| Model | Covered | Off-manifold | FID | Precision | Recall |
|---|---|---|---|---|---|
| exact sampler | 8 | 0.010 | 0.004 | 0.965 | 0.971 |
| VAE | 8, 8, 8 | 0.427, 0.424, 0.421 | 0.015, 0.016, 0.014 | 0.619, 0.626, 0.635 | 0.974, 0.986, 0.994 |
| GAN | 8, 7, 6 | 0.102, 0.154, 0.184 | 0.006, 0.028, 0.052 | 0.897, 0.857, 0.825 | 0.793, 0.890, 0.813 |

**Hypothesis: held at step 3000.** The GAN has the lower off-manifold share in every seed and
misses modes in two of three; the VAE covers all 8. Two limits:

- At step 2000 the VAE scores 0, 0, and 5 covered modes. It does not miss modes there; 62-70% of
  its samples are stray, so few modes can hold 5% of all samples. The coverage metric is not
  independent of fidelity, and the VAE is still improving at step 3000.
- Three seeds show that the GAN can miss modes, not how often.

## Ten times the generator learning rate

Step 3000: 5, 5, 4 covered modes, off-manifold 0.407, 0.323, 0.405, FID 0.056, 0.148, 0.056. Early
checkpoints are close to a full collapse (0 or 1 mode, FID above 7 in all three seeds at step 500),
and the covered modes change between checkpoints. A single picture at the end hides this.

## Where FID ranks the wrong way

| Sampler | Covered | Off-manifold | FID |
|---|---|---|---|
| every second mode only | 4 | 0.011 | 0.002 |
| one wide Gaussian | 0 | 0.938 | 0.005 |
| all modes, uneven 70/30 | 8 | 0.010 | 0.264 |
| one mode only | 1 | 0.011 | 7.354 |

- Four alternate modes, and one wide Gaussian, have the mean and covariance of the ring: mean 0
  and variance r^2/2 + 0.01 = 2.01 on each axis. Their true FID is exactly 0. This follows from
  symmetry; the samplers were built to show it.
- A trained case: the 10x GAN, seed 1, step 2500 has 5 modes, 49% stray samples, and FID 0.020. The
  baseline GAN, seed 1, step 3000 has 7 modes, 15% stray, and FID 0.028.
- Every VAE beats GAN seeds 1 and 2 on FID with more than twice the stray mass.
- FID is right when the collapse moves the mean: one mode only scores 7.35.

## Five discriminator steps, step 2000

Covered 5, 4, 4 against 8, 7, 6 with one step. Off-manifold 0.118, 0.122, 0.143 against 0.163, 0.227,
0.353. FID 0.223, 2.260, 1.547. In these three seeds the stronger discriminator gave cleaner samples and
worse coverage. Covered modes at step 500 were 4, 4, 2, so most of the loss came early.

Recall misleads here: seed 1 covers 4 of 8 modes with recall 0.876. The four missing modes hold only
0.05-0.3% of the samples each, yet 89% of the real points there count as recalled. Just 37 fake points do
this. They are rare points on or near the missing modes, so their third neighbour is far away: median ball radius 0.23,
against 0.009 for a fake point on a covered mode. Recall by nearest neighbours asks "is anything
near here?", not "is there enough?". Read it next to the mode shares.
