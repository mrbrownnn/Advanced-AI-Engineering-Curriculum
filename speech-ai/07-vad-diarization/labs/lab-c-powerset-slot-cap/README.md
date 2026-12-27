# LAB C — Powerset Segmentation and the Slot Cap

**Hardware**: CPU
**Effort**: 4h

Spec: [README §06 LAB C](../../README.md#06-engineering-labs) (Lesson 7.5).

## Situation

Your segmentation model needs an onset threshold, and every new customer needs a new one.
Someone proposes powerset training: one softmax over speaker sets, no threshold. The price
is a hard limit. With m = 2, a frame with three speakers has no class. You will write both
losses, train the same small network with each, and measure what you gain and what the limit costs.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

1. `starter/powerset.py` (torch): the class list, targets for frames that exceed m, the two
   permutation-invariant losses, and the two decoders.
2. `starter/frame_score.py` (numpy): miss, false alarm, and confusion per frame with one label
   mapping per chunk, DER over any set of frames, and the miss floor.

Provided, read it: `../_shared/segkit.py` generates the chunks and holds the network and the
training loop. In each chunk every speaker is a fresh random vector, so the network can only
learn "these frames sound alike".

**This is a toy.** There is no audio, the network has two small attention layers, and its DER
is high. Compare the arms with each other, never with a published segmentation model.

The spec suggests a Colab GPU for training. The toy trains on a CPU in a few seconds per loss,
so no notebook is needed.

## Experiment

`run_losses.py` trains three models on the same chunks in the same order: multi-label, powerset
with m = 2, and powerset with m = 3. The third is a control. Its classes cover three speakers,
so its floor on three-speaker frames is zero. The script then scores two test sets by overlap
depth, and sweeps the threshold of the multi-label model.

## BREAK

- Four-speaker chunks: the training cap was K = 3. Which component grows, and at which depth?
- Three-way overlap: compare the measured miss with your floor. Then compare the m = 2 and m = 3
  models. Is the class limit really what costs you the third speaker?
- Move the `min` in `pit_bce` from chunks to frames. The loss gets smaller. What gets worse?

This lab has no planted bug; Lab D has one.

## Coverage of the spec

| §06 item | Here | Left for a real model |
|---|---|---|
| Multi-label PIT and powerset losses | written and trained | the pinned segmentation task on real chunks |
| K and m | K = 3, m = 2 and 3 | K chosen from your data (97% rule in Lesson 7.5) |
| Chunk duration | fixed at 40 frames; change `FRAMES` yourself | 5 s, 10 s, and 16 s chunks |
| Simulated against real training data | simulated only | fine-tuning on real meetings |
| Frame DER by depth, threshold sweep, floor | experiment | the same tables, plus a second training seed |

## Run

```bash
cd 07-vad-diarization/labs/lab-c-powerset-slot-cap
python -m pytest tests -q
python experiments/run_losses.py   # about 15 s, most of it training
```

Needs `torch` (CPU).

## Submit

`report.md`, your `starter/`, and the `results/` directory you cite.
