# LAB C — Layer Probing with a Weighted Sum

**Hardware**: CPU
**Effort**: 5h

Spec: [README §06 LAB C](../../README.md#06-engineering-labs) (Lesson 3.6).

## Situation

A team must choose which layers of a frozen encoder feed a phone recognizer and a speaker
classifier. One engineer wants the last layer. Another wants a learned weighted sum and says
that its weights show which layer matters. You will build the probe, measure every layer, and
test both opinions.

§06 asks for a GPU and two released checkpoints. This package keeps the protocol and replaces
the checkpoints with two tiny encoders, already trained on synthetic feature sequences. **The
numbers are results about these toys, not about HuBERT or WavLM.**

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

`starter/probes.py`: softmax layer weights, the weighted sum, per-layer scaling, the probe,
phone error rate, and a paired interval over seeds.

Provided, read them:

- `starter/training.py`: frozen feature extraction and the training loop.
- `../_shared/toyssl.py`: the synthetic language, the encoder, and its masked pre-training.
  `toy-cluster` predicts offline cluster ids. `toy-denoise` also corrupts 20% of its inputs and
  keeps the clean labels. State 0 is the output of the convolutional front; 1 to 6 are blocks.
  `python ../_shared/toyssl.py` retrains both in about a minute. You do not need to.

Phones are scored as phone error rate after collapsing repeated frame labels. A single
wrong frame inside a phone costs two or more edits, so these rates look high.

## BREAK

1. Unequal budgets: the experiment also trains the last layer for 500 steps and the weighted sum
   for 10. What happens to the ranking? Which column of a results table would warn a reader?
2. Read the weights with and without per-layer scaling. Which conclusion changes?
3. Compare the layer with the largest weight to the best single-layer probe. If they differ,
   propose a reason and test it. Changing `steps` in `fit()` is a good start.

Reject the hypothesis if the last layer is within the interval of the weighted sum on both tasks.

## Coverage of the spec

| §06 item | Here | Left for real checkpoints |
|---|---|---|
| Every layer, two tasks, weighted sum, three seeds | toy encoders | extract 13 states per utterance with `output_hidden_states=True`, frozen, no gradients |
| Phone recognition | frame classifier, collapsed | a corpus with phone alignments, or a CTC probe |
| Speaker identification | 16 synthetic parameter sets | consented, licensed speaker data; disjoint recording sessions |
| Learned weights and intervals | over probe seeds | add checkpoints or data splits as units |
| Probe size | linear only | repeat with one hidden layer |
| Unequal budget | experiment | same |

For the real run, keep `probes.py` and replace `extract()`. Cache the states to disk first. Check
each checkpoint's input normalization setting before extraction (Lesson 3.2).

## Run

```bash
cd 03-self-supervised-speech-representations/labs/lab-c-layer-probing
python -m pytest tests -q
python experiments/run_probes.py     # about 15 s; writes results/<stamp>-probes/
```

## Submit

`report.md`, your `starter/`, and the `results/` directory you cite.
