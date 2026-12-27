# LAB C — Transducer Memory: Dense, Pruned, and Fused

**Hardware**: CPU
**Effort**: 4h

Spec: [README §06 LAB C](../../README.md#06-engineering-labs) (Lesson 5.4).

## Situation

A transducer training job runs out of memory on long transcripts. You have three ways to
compute the loss: dense, tiled (the joint is recomputed in backward, piece by piece) and
pruned. You will write all three, prove that they agree where they should, and measure
what each one costs.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

`starter/transducer.py`, in this order:

1. the counting functions;
2. `dense_lattice` and `lattice_loss`: from the V-wide joint to two numbers per node, then the recursion;
3. `tiled_lattice`: the same numbers with less memory;
4. `simple_lattice`, `prune_starts`, `pruned_lattice`: a cheap additive joiner, windows from its gradients, and the full joiner inside the windows only.

Work on small shapes in `float64` first. The tests compare with an enumeration of all alignments.

Provided in `../_shared/`, read them: `rnnt_model.py` (a tiny transducer and synthetic
token features) and `peakmem.py` (peak live tensor bytes, forward and backward).

**This is your PyTorch code on a CPU. It is not k2, torchaudio or a fused GPU kernel.**
The memory laws carry over; the constants and times do not. There is no audio: "TER" is the
token error rate of the toy.

## BREAK

1. Train with `s_range` 1 and 2. Then run `--stack 3`, which gives the same tokens fewer frames. Explain each error message with one inequality.
2. Compare padded and useful bytes with and without length bucketing.
3. Decode with the other blank convention than the one used in training.

There is no planted bug in this lab. Lab A has one.

## Coverage of the spec

| §06 item | Here | Left for real libraries |
|---|---|---|
| Dense against pruned memory, U, V, batch | measured on CPU, T = 125 | torchaudio `rnnt_loss` and k2 pruned loss on your GPU |
| Fused kernel | replaced by tiled recomputation | a fused joint-and-loss kernel, if you have one |
| Step time | measured on one CPU thread | GPU step time |
| Loss agreement | exact against enumeration | your library against this code on one small batch |
| `s_range` against dev WER | tiny model, token error rate | your recipe, with its warm-up of the loss scales |
| Length bucketing | arithmetic on 512 synthetic lengths | your manifest |

## Run

```bash
cd 05-ctc-transducer-asr/labs/lab-c-transducer-memory
python -m pytest tests -q
python experiments/run_memory.py                      # writes results/<stamp>-memory/
python experiments/run_prune_training.py              # writes results/<stamp>-prune-training/
python experiments/run_prune_training.py --stack 3
```

## Submit

`report.md`, your `starter/`, and the `results/` directories you cite.
