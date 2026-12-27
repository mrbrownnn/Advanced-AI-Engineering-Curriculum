# LAB C — Listening Test vs a Pinned MOS Predictor

**Hardware**: CPU
**Effort**: 4h

Spec: [README §06 LAB C](../../README.md#06-engineering-labs) (Lessons 12.4, 12.5).

## Situation

A TTS team wants to stop paying for listening tests and use an automatic MOS predictor. You
have to say when that is safe. First you need honest intervals for the listeners. Then you
compare the ranking of five systems by listeners and by a predictor, and break the predictor
in three ways.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

1. `starter/listening.py`: the t-interval, a bootstrap over listeners and items, MUSHRA
   post-screening, and a check whether intervals are separated.
2. `starter/agreement.py`: the affine map of the UTMOS Space, SRCC with ties, system means,
   and the items with the largest gaps.

Provided, read them: `panel.py` simulates listeners. `toy_predictor.py` makes vowel-like
sounds with defects and trains a small predictor on them.

**The listeners are simulated and the predictor is a toy.** The predictor copies the
mechanism that Lesson 12.5 describes: a 16 kHz input, one output per frame, a table of judges
of which one fixed row is used, and `2 * mean + 3`. It is a ridge regression on band energies.
Its scores say nothing about UTMOS. Listener opinion is an assumed function of the
severity of a defect, so the true ranking is known.

## BREAK

`experiments/run_ranking.py` contains three breaks. For each one, say whether it changes the
ranking, the level, or both.

1. One system gets short gaps, a defect that is not in the training data.
2. The sample-rate path changes: interpolation without a filter, or 24 kHz samples passed on
   as if they were 16 kHz.
3. The judge index changes from 28 to one of eight others.

`experiments/run_panel.py` adds assessors who move the sliders at random. This lab has no
planted bug.

## Coverage of the spec

| §06 item | Here | Left for real listeners and the real predictor |
|---|---|---|
| ACR and MUSHRA means with both intervals | exact method, simulated ratings | a 12-item test with at least 8 real listeners |
| BS.1534-3 post-screening | exact rule | P.808 gold and trapping questions for crowd workers |
| Predicted MOS, SRCC, per-item gaps | toy predictor | the UTMOS Space at revision `47212055c2ecfb02d40cec2395233b83295d3d30` on 3-5 real TTS systems |
| Out-of-domain system | unseen synthetic defect | another language or a real codec artefact |
| Resampling change | on the toy | native rate against 16 kHz input |
| Judge index | 28 of 60 in the toy | replace 288 of 3000 with a few others |

If you test real people, tell them what the test is for and store no names with the ratings.

## Run

```bash
cd 12-speech-evaluation/labs/lab-c-listeners-vs-predictor
python -m pytest tests -q
python experiments/run_panel.py      # writes results/<stamp>-panel/
python experiments/run_ranking.py    # writes results/<stamp>-ranking/ (about 15 seconds)
```

## Submit

`report.md`, your `starter/`, and the `results/` directories you cite.
