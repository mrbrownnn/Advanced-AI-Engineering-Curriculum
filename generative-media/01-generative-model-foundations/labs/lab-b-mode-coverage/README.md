# LAB B — Mode Coverage: GAN vs VAE on a 2-D Mixture

**Hardware**: CPU
**Effort**: 1.5h

Spec: [README §06 LAB B](../../README.md#06-engineering-labs) (Lessons GM1.3 and GM1.4, Incident GM1.1).

## Situation

A release gate asks for a better FID. You want to know which failures that gate lets
through. The data is a ring of 8 equal Gaussians in 2-D, so you can count covered modes and
stray samples exactly, and check every summary metric against the truth.

"FID" here means the FID formula on the raw 2-D points. There is no Inception network.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

1. `starter/metrics.py`: JSD and the GAN value, mode shares, covered modes, off-manifold
   share, the Fréchet distance, and precision/recall with nearest-neighbour balls.
2. `starter/gan.py`: the losses and the two update steps. The training loop is provided.

Provided, read them: `ring.py` (the data and an exact sampler), `ring_vae.py` (the VAE; it
uses `gaussian_kl` and `reparameterize` from your Lab A, so finish those first), and
`bugged_evaluator.py` (the evaluation protocol).

## BREAK

1. Planted bug: every experiment scores models through `starter/bugged_evaluator.py`. Its
   scores are repeatable and look sane, but they are wrong. Get `metrics.py` right first.
   Then find the bug by measuring: score a sampler whose true answer you know, at several
   sample counts. Fix it in place **before** you run the experiments.
   `tests/test_break.py` stays red until you do.
2. Run `run_fid_break.py`. It trains the GAN with a generator learning rate 10x higher than
   the discriminator's, and scores five samplers built by hand. Find pairs that FID ranks
   the wrong way, and explain each from the two numbers FID keeps: a mean and a covariance.
3. Look for a run where recall is high although modes are missing. Which samples cause it?

## Coverage of the spec

| §06 item | Here | Left for you |
|---|---|---|
| GAN and VAE, 3 seeds, fixed evaluation | `run_families.py` | more seeds, other widths |
| Learning-rate ratio | 1x and 10x | ratios in between, or below 1 |
| Discriminator steps per generator step | 1 and 5 (`run_d_steps.py`) | equal total work instead of equal generator steps |
| Covered modes, off-manifold share, 2-D FID, precision, recall | yes, every 500 steps | a plot of the curves |
| Latent geometry (Lesson GM1.4) | not measured | decode a straight line between two latents of the VAE and report its off-manifold share |
| Real images and Inception features | not used | the same protocol on your own generator |

A sample is on a mode when it is within 3 standard deviations of the centre. Even exact
samples miss this 1.1% of the time (`exp(-4.5)`), so 0.011 is the floor, not 0.

## Run

```bash
cd 01-generative-model-foundations/labs/lab-b-mode-coverage
python -m pytest tests -q
python experiments/run_families.py    # about 25 s; writes results/<stamp>-families/
python experiments/run_fid_break.py   # about 15 s; writes results/<stamp>-fid-break/
python experiments/run_d_steps.py     # about 25 s; writes results/<stamp>-d-steps/
```

## Submit

`report.md`, your `starter/` with the repaired evaluator, and the `results/` directories you cite.
