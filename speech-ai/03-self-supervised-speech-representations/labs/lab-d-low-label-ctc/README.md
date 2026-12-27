# LAB D — Low-Label CTC Fine-Tuning Policies

**Hardware**: CPU
**Effort**: 6h

Spec: [README §06 LAB D](../../README.md#06-engineering-labs) (Lesson 3.7).

## Situation

You have a pre-trained encoder and very few transcripts. Everyone has an opinion: train the
head first, keep the convolutional front frozen, re-initialize the top blocks, mask more. You
will compare these policies at two label budgets, with intervals that say what they cover. You
will also write the load check that stops a run with an uninitialized tensor.

§06 asks for a GPU and wav2vec 2.0 BASE. This package keeps the policies and the statistics
and uses a tiny encoder that was pre-trained on synthetic feature sequences. Its budgets are
8 and 48 utterances, the same 1 to 6 ratio as 10 min and 1 h. **The error rates are results
about this toy, not about wav2vec 2.0.**

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

`starter/finetune.py`: the freezing schedule, top-block re-initialization, the CTC frame
budget, greedy decoding, the tensor report, the load check, and a paired bootstrap.

Provided, read them:

- `starter/toy_ctc.py`: loading, data, the CTC training loop and scoring. The loading fault is **simulated**.
- `../_shared/toyssl.py`: the synthetic language and the encoder. Words are phones here, so the
  error rate is a token error rate.

## BREAK

1. Unfreeze the front. Does the toy confirm the usual advice? Say why it may differ from a real encoder.
2. Load the checkpoint without `masked_spec_embed`. Read the tensor report. Then compare
   `mask_time_prob` 0 and 0.05: which run fails, and which one hides the problem?
3. Falsify: if the re-initialization gain is within its interval at both budgets, reject the hypothesis.
4. Compare each bootstrap interval with the three seed differences. Find a row where they
   disagree and explain which uncertainty the interval leaves out.

## Coverage of the spec

| §06 item | Here | Left for the real model |
|---|---|---|
| Four policies, two budgets, three seeds | toy | wav2vec 2.0 BASE on 10 min and 1 h subsets you may use |
| `mask_time_prob` 0.05 and 0.65 | toy | same values in the fine-tuning config |
| Error rate with paired bootstrap | token error rate, test set only | word error rate, plus a dev set for every choice |
| Training time | toy seconds | seconds and memory on your GPU |
| Load warnings, `masked_spec_embed` | simulated fault | load `facebook/wav2vec2-base-960h` before and after PR #49386 and print the same report |
| Unfreeze the front | toy | `freeze_feature_encoder` on and off |

For the real run, keep `set_trainable`, `load_problems` and `paired_bootstrap`; adapt the parameter names.

## Run

```bash
cd 03-self-supervised-speech-representations/labs/lab-d-low-label-ctc
python -m pytest tests -q
python experiments/run_policies.py     # about 30 s; writes results/<stamp>-policies/
```

## Submit

`report.md` with the manifest, your `starter/`, and the `results/` directory you cite.
