# LAB B — Masking and Objective Calibration

**Hardware**: CPU
**Effort**: 4h

Spec: [README §06 LAB B](../../README.md#06-engineering-labs) (Lessons 3.3, 3.4 and 3.5).

## Situation

A pre-training run looks healthy: the loss falls and nothing crashes. Nobody logged the
masked fraction or the codebook usage. You will write the masks, the losses and the frozen
quantizer, and check each one against a number you can compute by hand. Then you will break
them in three ways that do not crash, and learn which log line shows each break.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

1. `starter/masking.py`: the two conventions, the expected masked fraction, a seeded span
   sampler, and span lengths.
2. `starter/objectives.py`: negatives, contrastive loss, perplexity and diversity loss,
   HuBERT-style cluster loss, BEST-RQ labels, and code usage.

Provided, read it: `starter/toy_quantizer.py` trains a tiny codebook and context network with
your mask and losses. Its data are synthetic class sequences.

## BREAK

1. Paste the paper's p = 0.065 as `mask_prob`. What fraction is masked now?
2. Train with diversity weight 0. Compare contrastive loss **and** perplexity with weight 0.1.
3. Give BEST-RQ inputs with a constant offset and turn normalization off. Count the codes used.

The experiment runs all three. None raises an error. For each, write the check that you would add to a real run.

## Coverage of the spec

| §06 item | Here | Left for a real model |
|---|---|---|
| Masked fraction, span lengths | exact formula and sampled masks | log the realized fraction per batch |
| Loss at random initialization | independent random vectors, four sizes | a real network, whose outputs are correlated over time |
| Diversity weight | toy training, 32 codebook entries | perplexity per group over a long run |
| BEST-RQ normalization | synthetic skewed inputs, 512 codes | 8192 codes on log-mel frames |

## Run

```bash
cd 03-self-supervised-speech-representations/labs/lab-b-masking-objectives
python -m pytest tests -q
python experiments/run_calibration.py     # about 10 s; writes results/<stamp>-calibration/
```

## Submit

`report.md`, your `starter/`, and the `results/` directory you cite.
