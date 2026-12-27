# LAB A — Frame-Count and Padding Conformance

**Hardware**: CPU
**Effort**: 2h

Spec: [README §06 LAB A](../../README.md#lab-a--frame-count-and-padding-conformance) (Lessons 2.1 and 2.2).

## Situation

Two frontends return matrices of the same shape, yet the first word of each clip scores
worse with one of them. A third frontend returns fewer frames. Before anyone looks at a
model, you must say which frames may differ, by how much, and why. You predict this from
the framing rules and then compare the prediction with `torch.stft`.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

`starter/framing.py`, in this order: `window`, `frame_count`, `frame_centers`,
`edge_frames`, `pad`, `power_spectrogram`, `split_diff`. Each docstring is the contract.

Provided: `../_shared/signals.py` makes tones, noise, a loud onset and synthetic "words".
No audio here is recorded speech.

## BREAK

1. Look at the 0.3 s clip (4,800 samples), then at clips shorter than one frame. What does
   the snip convention return for them, and what would your service do with that?
2. Look at the loud onset. Is it really the clip whose edges differ most? Check both statistics.
3. Give one side of a comparison the symmetric Hann window. Use `split_diff` to show how a
   window mismatch looks different from a pad-mode mismatch.

This lab has no planted bug. Lab C has one.

## Coverage of the spec

| §06 item | Here | Left for you |
|---|---|---|
| `torch.stft`, zero and reflect padding | measured | repeat with your pinned version |
| `librosa.stft` | its rule only: zero padding | run it and diff against your matrix |
| Kaldi-compatible `fbank` | its rule only: count and grid | run it; it also changes window, pre-emphasis and FFT size |
| Clip length, including shorter than a frame | measured | |
| Real clips | synthetic only | three clips of your own, one shorter than 1 s |

## Run

```bash
cd 02-spectral-features/labs/lab-a-frame-conformance
python -m pytest tests -q
python experiments/run_conformance.py      # writes results/<stamp>-conformance/
```

## Submit

`report.md`, your `starter/framing.py`, and the `results/` directory you cite.
