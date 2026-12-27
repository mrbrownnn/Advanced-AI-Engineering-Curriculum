# LAB E — Fine-Tuning on Predicted Mels

**Hardware**: CPU (the spec's COLAB run with released checkpoints is left to you)
**Effort**: 3h

Spec: [README §06 LAB E](../../README.md#06-engineering-labs) (Lessons 9.5 and 9.7).

## Situation

The vocoder sounds fine on mels taken from recordings and dull on mels from your acoustic model.
Someone proposes to fine-tune it on predicted mels. That can help, and it can also bend the vocoder
around a bug. You will write the split, the pairing check, the scores and the release rule, and
then let the rule decide.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

Finish `melspec.py` of [LAB B](../lab-b-mel-contract-diff/) and `metrics.py` of
[LAB C](../lab-c-vocoder-families/) first. This lab imports both.

`starter/finetune.py`: a split that holds out speakers *and* texts, a check that a mel can belong to
an audio clip, two scores, the choice of the fine-tuning length on validation clips, and the
decision on test clips.

Provided, read them: `acoustic.py` is a toy acoustic model in teacher-forcing mode.
`labs/_shared/toyvoc.py` is the toy vocoder and its training loop.

**These are toys.** The vocoder predicts a log magnitude spectrum by regression. There is no
waveform, no adversarial loss and no listener. "Error" is distance to the recording's spectrum in
nats. The margins (minimum gain 0.02, allowed regression 0.05) were fixed before the first run.

The experiment also trains a *control*: the same extra steps on ground-truth mels. Without it you
could not tell "predicted mels helped" from "more training helped".

## BREAK

The last block fine-tunes on mels from an extractor with the wrong f_max. The error on those mels
falls. Decide whether the mismatch is fixed: run the same tuned vocoder on correct mels.

There is no planted bug in this lab.

## Coverage of the spec

| §06 item | Here | Left for a GPU and released checkpoints |
|---|---|---|
| Fine-tune on teacher-forced mels | toy, three lengths and a control | HiFi-GAN from your acoustic model's teacher-forced mels |
| Universal BigVGAN with matching f_max | a wider toy trained on other speakers | `fmax8k` variant of BigVGAN v2 |
| Held-out speakers and texts | both unseen | the same split on your corpus |
| Paired scores | spectral error, intervals over speakers | proxies and a listening test |
| Mel L1 against predicted and true mels | measured | the same |
| Mismatched extractor | measured | the same, on a copy you throw away |

For the real run: export teacher-forced mels with the vocoder's own extractor settings, run
`check_pair` on every clip, save checkpoints often, and evaluate each one with the rule you wrote here.

## Run

```bash
cd 09-neural-vocoders/labs/lab-e-predicted-mel-finetune
python -m pytest tests -q
python experiments/run_finetune.py     # about 20 s; writes results/<stamp>-finetune/
```

In the printed table, `spec` is the error against the recording. `in` is the output's mel against the
mel that was fed in. `true` is the output's mel against the ground-truth mel.

## Submit

`report.md`, your `starter/finetune.py`, and the `results/` directory you cite.
