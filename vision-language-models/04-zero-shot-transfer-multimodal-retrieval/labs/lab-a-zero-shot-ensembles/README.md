# LAB A — Zero-Shot Classifiers, Ensembles, and the Random-Descriptor Control

**Hardware**: CPU
**Effort**: 3h

Spec: [README §06 LAB A](../../README.md#06-engineering-labs) (Lessons 4.1 and 4.2).

## Situation

Your team has one frozen dual encoder and a list of ten classes. Somebody reports that "better prompts"
gained two points. You build the classifiers yourself and check the claim on the same images, with a
control that has the same length but no meaning.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

`starter/classifier.py`, seven short functions:

- the embedding-space ensemble, with and without the last normalization, and the probability-space ensemble;
- the descriptor score, and a softmax that does not overflow;
- top-k hits with a stated tie rule, and a bootstrap interval for two systems that saw the same images;
- one cut-off per class, for tags that can occur together.

Provided, read them: `../_shared/toy_world.py` draws shapes and writes captions. `../_shared/toy_clip.py`
loads two small trained checkpoints, `a` and `b` (same recipe, other seed).

**The checkpoints are toys.** They have about 94 thousand weights and were trained for a minute on drawn shapes. Their
accuracy says nothing about CLIP. The descriptors were written by hand in place of a language model.
The test images are smaller and noisier than the training images, so that accuracy is not near 100%.

## BREAK

`experiments/run_breaks.py` does four things to a classifier that works. Predict each one first.

1. A transform written by hand: squash instead of crop, no mean and std, or both.
2. Ten synonyms added to the ten candidates.
3. Softmax above 0.5 used as "this tag is present" on images with two shapes.
4. Another logit scale.

The ensemble without the last normalization is in `run_prompts.py`. This lab has no planted bug; Lab B has one.

## Coverage of the spec

| §06 item | Here | Left for a real model |
|---|---|---|
| Bare, one template, 7 templates | two toy checkpoints | CLIP or SigLIP on a 10-class photo set, with the checkpoint's own transform |
| Ensemble rules, logit scale, class-vector norms | measured | the 80-template list |
| Descriptors | 3 per class, by hand | descriptors from a language model, generated once and saved |
| Random descriptors | 10 draws of random words | random characters as well, as WaffleCLIP does |
| Candidate set, transform, 0.5 cut-off | measured | your class list and your labelled tags |

## Run

```bash
cd 04-zero-shot-transfer-multimodal-retrieval/labs/lab-a-zero-shot-ensembles
python -m pytest tests -q
python experiments/run_prompts.py    # writes results/<stamp>-prompts/
python experiments/run_breaks.py     # writes results/<stamp>-breaks/
```

Each script takes a few seconds and needs CPU `torch`.

## Submit

`report.md`, your `starter/`, and the `results/` directories you cite.
