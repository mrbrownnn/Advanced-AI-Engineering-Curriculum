# LAB E — Word Timestamps at Tight Tolerance

**Hardware**: CPU
**Effort**: 3.5h

Spec: [README §06 LAB E](../../README.md#06-engineering-labs) (Lesson 6.4).

## Situation

A redaction service silences names in audio by their word times. The vendor reports "words
within 200 ms: good". Then a review finds first syllables of names that are still audible,
often after someone paused. You will build both kinds of word timing, measure them at the
tolerance that redaction needs, and find out where the errors are.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

1. `starter/align.py`: normalization, median filter and DTW for cross-attention, and a CTC
   forced aligner as the baseline.
2. `starter/timing.py`: word starts, tolerance curves with counts, the after-a-pause slice,
   and a calibration that finds which heads follow the audio.

Provided, read it: `toy_attention.py`. It generates clips with exact word times, attention
maps for 24 heads, and CTC posteriors. **No model runs.** The sizes in `Shape` are invented,
so *which method wins on ordinary words* is an assumption. But no rule in the generator
mentions pauses: it only leaves them empty. What happens there comes from your aligner.

The matrix has one row for the last prefix token and one for the end token. Their times are
not used, but the rows matter: they can take the silence at both ends.

## BREAK

`run_tolerance.py` ends with both:

1. A "tuned" checkpoint whose heads moved, read with the base model's head list. Then the
   list from your calibration.
2. The same sentence with and without 2 s of silence before the middle word.

Then try one repair for the pause error yourself, for example cut the audio at long pauses
first, and measure it on clips you have not looked at.

## Coverage of the spec

| §06 item | Here | Left for a real checkpoint |
|---|---|---|
| Attention DTW against forced alignment | both algorithms, generated inputs | `word_timestamps=True` and a CTC aligner on the same clips |
| Tolerance 20, 50, 100, 200 ms, `medfilt_width` | experiment | the same curve with counts |
| Position in window, after pauses | experiment | add words cut by the 30 s border, which this toy does not contain |
| Wrong alignment heads | simulated checkpoint | print the checkpoint's own `alignment_heads` |

On real data: use at least 20 clips with hand-checked word boundaries. Confirm the exact
order of steps in `find_alignment` at the pinned commit before you compare numbers.

## Run

```bash
cd 06-encoder-decoder-asr/labs/lab-e-word-timestamps
python -m pytest tests -q
python experiments/run_tolerance.py    # writes results/<stamp>-tolerance/, about 5 s
```

## Submit

`report.md`, your `starter/`, and the `results/` directories you cite.
