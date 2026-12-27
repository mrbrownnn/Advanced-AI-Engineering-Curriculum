# LAB B — Embeddings and the Clustering Threshold

**Hardware**: CPU
**Effort**: 3.5h

Spec: [README §06 LAB B](../../README.md#06-engineering-labs) (Lessons 7.3 and 7.4).

## Situation

A meeting product puts the wrong name on some turns. One engineer wants a better encoder.
Another wants a different clustering threshold. Both could be right, and both would be
guessing. You will build the two stages, hold one fixed while you move the other, and find
out what a run with the true speaker count can and cannot tell you.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

1. `starter/embedding.py`: statistics pooling and AAM-softmax logits (torch), the conversion
   between cosine and distance, and the equal error rate.
2. `starter/clustering.py`: agglomerative clustering with centroid linkage, the turns that end
   up with the wrong name, and an error attribution that includes the base rate.

Provided, read it: `../_shared/diarkit.py`. A "speaker" there is a random offset and spread on
20 feature dimensions. It also has the session generator, the trainer that uses your pooling
and margin loss, and a toy VBx.

**Everything is simulated.** The encoder trains in a few seconds on invented features. Its EER
is not comparable to any published EER. Turn boundaries are known, so miss and false alarm are
zero and every error you see is an identity error.

## Experiment

`run_threshold_sweep.py` does five things: EER for four segment lengths, a threshold sweep for
AHC and VBx, the oracle-count run, an attribution of the errors that remain, and three breaks.
"Two pass" is a second oracle-count arm. It clusters only the turns that are at least 1 s long
and mostly clean, and then gives every other turn to the nearest centroid.

## BREAK

The script covers similar voices, a channel change in mid-session, and a forced wrong count.
Say for each whether a new threshold could repair it. Then choose one more break of your own.
This lab has no planted bug; Lab D has one.

## Coverage of the spec

| §06 item | Here | Left for real models |
|---|---|---|
| AHC with centroid linkage | exact, same partition as SciPy | the pinned `AgglomerativeClustering` |
| VBx, `Fa`, `Fb` | toy with simple PLDA, one setting | the pinned `VBxClustering` with its own PLDA |
| EER per duration, cosine distributions | simulated frames | a pinned ECAPA model on a versioned pair list |
| Overlap excluded or kept | experiment | `embedding_exclude_overlap` in the pinned pipeline |
| Oracle and estimated count | experiment | the same two runs on meetings with references |

## Run

```bash
cd 07-vad-diarization/labs/lab-b-embedding-threshold
python -m pytest tests -q
python experiments/run_threshold_sweep.py   # about 12 s
```

Needs `torch` (CPU).

## Submit

`report.md`, your `starter/`, and the `results/` directory you cite.
