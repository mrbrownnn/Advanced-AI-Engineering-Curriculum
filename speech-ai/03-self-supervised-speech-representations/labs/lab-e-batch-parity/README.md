# LAB E — Batch and Normalization Parity

**Hardware**: CPU
**Effort**: 3h

Spec: [README §06 LAB E](../../README.md#06-engineering-labs) (Lesson 3.2 and Incident 03.1).

## Situation

A team moved from one clip at a time to dynamic batching. Error rates went up for short clips
only. Padding can leak into the result in three places: input normalization, normalization
layers inside the encoder, and attention. You will build a correct batch path, measure each
leak alone, and then audit a batching service that is almost right.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

`starter/batching.py`: input normalization, padding, the frame mask, padding ratios, the
parity measure, and length buckets.

Provided, read them:

- `starter/toy_asr.py`: a tiny recognizer for sequences of tones, and the clip generator.
- `fixtures/*.npz`: three trained toys. `toy-group` has group norm over time after the first
  convolution. `toy-layer` has layer norm at each step. `toy-layer-raw` is like `toy-layer` but was
  trained without input normalization, as some WavLM checkpoints are. None has ever seen
  padding. `python fixtures/make_checkpoints.py` retrains them in under a minute.

## BREAK

1. Give `toy-group` an attention mask. Does the mask repair it?
2. Normalize over the padded clip (`over="padded"`). Which checkpoint is safe?
3. Use the wrong `do_normalize` flag without any padding. Explain the result for `toy-group`
   from the shape of its first two layers.
4. Planted bug: `starter/bugged_batcher.py` returns features of the right shape and order. Most
   clips match single inference to float error. Some do not. Finish `batching.py` first, then
   find what the differing clips have in common. Fix it in place. `tests/test_break.py` stays red until you do.

Reject the hypothesis if the group-norm differences stay within your tolerance.

## Coverage of the spec

| §06 item | Here | Left for real checkpoints |
|---|---|---|
| Group norm against layer norm | toy recognizers | one BASE and one LARGE lv60 fine-tuned checkpoint |
| Ratios 0, 0.5, 0.67, 0.9; mask on and off | experiment | same settings through the feature extractor and the model |
| `do_normalize` | right flag, wrong flag, padded statistics | read it from `preprocessor_config.json` |
| WavLM `normalize` | imitated by `toy-layer-raw` | compare two WavLM checkpoints with different flags |
| Feature difference, transcript, error rate | token error rate on tones | word error rate on speech you may use |

Relative sizes do not transfer: a real encoder has other feature scales, more layers, and
position encodings that this toy lacks. The three leak paths do transfer.

## Run

```bash
cd 03-self-supervised-speech-representations/labs/lab-e-batch-parity
python -m pytest tests -q
python experiments/run_parity.py     # a few seconds; writes results/<stamp>-parity/
```

## Submit

`report.md`, your `starter/` with the repaired batcher, and the `results/` directory you cite.
