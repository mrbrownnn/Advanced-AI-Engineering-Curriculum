# LAB C — Compositional, Counting, and Negation Probes with a Text-Only Control

**Hardware**: CPU
**Effort**: 3h

Spec: [README §06 LAB C](../../README.md#06-engineering-labs) (Lessons 4.4 and 4.5).

## Situation

Users search for "a red circle above a blue square" and get the opposite. Before anyone retrains, you need to
know which kinds of query the index can tell apart. You also need to know whether your test could be passed without
looking at the image.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

1. `starter/probes.py`: true and false captions for eight probe types, accuracy with ties, the Wilson interval, the
   three Winoground scores, and a contrastive loss with false captions as extra candidates (PyTorch).
2. `starter/topk_sets.py`: all top-2 sets of 40 documents, the margin test, a training loss for free vectors, and a
   solution in 4 dimensions that you construct by hand.

Provided, read them: `../_shared/toy_clip.py` (two toy checkpoints), `../_shared/toy_world.py` (scenes and training
captions), `../_shared/text_lm.py` (a bigram model of the training captions that never sees an image).

**The encoders are toys trained on drawn shapes.** Nobody told them to ignore word order: more than half
of the training captions of two-shape scenes name the relation and both colours correctly. What they learned from that is your question.
In this world each shape has a favourite colour, as objects do in real text. That gives the text-only model
something to use.

## BREAK

1. False captions that are random word orders (`run_probes.py`, last row). Compare the encoder with the text-only column.
2. Each item scored with the image of another item (`run_probes.py`, last column).
3. A fine-tune on false captions, tested on captions from the same generator and on another wording (`run_heads.py`).

This lab has no planted bug; Lab B has one.

## Coverage of the spec

| §06 item | Here | Left for a real model |
|---|---|---|
| Swap, replace, add, count, negation | generated for drawn scenes | 30 or more pairs on your own images, checked by a person |
| Dual encoder and text-only LM | two toy checkpoints, a bigram LM | a real checkpoint, and a plausibility model or a small LM |
| Linear head on frozen text embeddings | trained and tested | the same head on your checkpoint |
| Winoground-style scores | generated image pairs | Winoground itself, under its licence |
| Free-embedding top-2 sets | complete | nothing: this experiment has no encoder |

## Run

```bash
cd 04-zero-shot-transfer-multimodal-retrieval/labs/lab-c-compositional-probes
python -m pytest tests -q
python experiments/run_probes.py       # writes results/<stamp>-probes/
python experiments/run_heads.py        # writes results/<stamp>-heads/
python experiments/run_topk_sets.py    # writes results/<stamp>-topk-sets/
```

Each script takes 5 to 15 seconds and needs CPU `torch`.

## Submit

`report.md`, your `starter/`, and the `results/` directories you cite.
