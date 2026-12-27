# LAB A — VAE Rate, Distortion, and Posterior Collapse

**Hardware**: CPU
**Effort**: 1.5h

Spec: [README §06 LAB A](../../README.md#06-engineering-labs) (Lessons GM1.1 and GM1.2).

## Situation

A VAE can report a good ELBO while its decoder ignores the latent code. You will write the
ELBO and the instruments that show this, map rate against reconstruction as beta changes,
and then give the decoder enough power to live without z.

The data is synthetic: 8x8 binary images of one pen stroke (`starter/strokes.py`). Each
stroke has four real factors: row, column, angle, and length. This replaces MNIST, so a
model trains in seconds and nothing is downloaded.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

Only `starter/vae.py`: the Gaussian KL per dimension, the reparameterized sample, the
reconstruction term, annealing, the training loss, the ELBO, bits per dimension, and two
instruments: `active_units` and `resample_effect`.

Provided, read them:

- `networks.py`: an encoder, an MLP decoder, and a small autoregressive decoder. The second
  one sees z and the true earlier pixels, so it can model the image without z.
- `trainer.py`: seeded training, held-out evaluation with fixed noise, and sampling.
- `strokes.py`: the data. Random pixel flips set a floor near 6.3 nats on the reconstruction term.

## BREAK

Collapse is the break in this lab; there is no planted bug (Lab B has one).

1. Run `run_collapse.py`. For each arm decide: is z ignored? Use the resample columns, not
   only the count of dimensions below 0.01 nats. A decoder that ignores z gives the same
   output for any z, so both resample numbers must be near 0.
2. The MLP decoder is the control: it can only draw a stroke by using z. Compare its count
   of dimensions below 0.01 nats with the autoregressive arm. What does the count prove?
3. Annealing changes the rate. Does it change the ELBO in the direction you expected?

## Coverage of the spec

| §06 item | Here | Left for you |
|---|---|---|
| beta 0.25, 1, 4 | both decoders, 3 seeds | finer steps between 1 and 4 |
| MLP and autoregressive decoder | yes | a stronger decoder |
| KL annealing on and off | autoregressive, beta 1, one schedule | other schedules, free bits |
| Latent size | 2, 4, 16, 32 with the MLP decoder, one seed for all but 16 | the same sweep with the autoregressive decoder |
| ELBO, reconstruction, total and per-dimension KL, active units | yes, per run in `raw.jsonl` | |
| Sample grids at fixed seeds | text grids from the prior, MLP decoder | call `trainer.sample` for the autoregressive decoder |
| MNIST | not used | repeat on MNIST and compare the shape of the curves, not the nats |

## Run

```bash
cd 01-generative-model-foundations/labs/lab-a-vae-rate-distortion
python -m pytest tests -q
python experiments/run_rate_distortion.py   # about 20 s; writes results/<stamp>-rate-distortion/
python experiments/run_collapse.py          # about 25 s; writes results/<stamp>-collapse/
```

## Submit

`report.md`, your `starter/vae.py`, and the `results/` directories you cite.
