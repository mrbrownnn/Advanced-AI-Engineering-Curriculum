# LAB D — Consent and Watermark Robustness Audit

**Hardware**: CPU
**Effort**: 4h

Spec: [README §06 LAB D](../../README.md#06-engineering-labs) (Lesson 10.6).

## Situation

A cloned-voice product must do two things. Before release it must prove that this voice may
say this, here and now. After release it must recognise its own audio, also after someone
edited it or cut a piece out. You will build the consent gate, and you will audit a
watermark detector: calibrate a rule, measure false positives, and list what it misses.

The work is on the defending side: checking consent, measuring a detector, and stating its
limits. All sound is synthetic. The edits are ordinary signal processing that audio meets
on its way to a listener.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

1. `starter/audit.py`: the flagged fraction, regions of flagged frames, calibration on clean
   clips, Wilson intervals, attribution with a refusal option, and the chance of a false
   match.
2. `starter/consent.py`: all reasons to refuse a request, and a job that checks consent,
   embeds, verifies, checks consent again, and logs one entry.

Provided, read them: `toy_audio.py` has four kinds of clean sound and the edit suite.
`toy_seal.py` is a **toy watermark, not AudioSeal**. It adds a keyed pattern and finds it by
correlation. It has the same interface: `alpha`, frame scores, a 16-bit message. It was
never trained against edits, so its weak points are its own.

## BREAK

1. Splice 2 s of marked sound into 10 s of clean sound. Compare the fraction rule with the
   region rule.
2. Resample 16 -> 24 -> 16 kHz, and run the toy codec. Report every case that each rule misses.
3. The calibrated fraction was fitted on 5 s clips. How many flagged frames does it allow in a
   60 s clip? Test it.
4. In `toy_seal.py` the flag threshold is 3 standard deviations. Set it to 2 and run again.
   Which slice reacts first?

There is no planted bug in this lab.

## Coverage of the spec

| §06 item | Here | Left for a real detector |
|---|---|---|
| AudioSeal on TTS output | toy watermark, toy sound | AudioSeal at the pinned commit; resample to 16 kHz before embedding and detection |
| Human speech slices | four synthetic slices | your own consented or licensed speech, one slice per channel |
| Edit suite | nine edits plus gain | the same, plus a neural codec and your delivery channel |
| Calibration, TPR/FPR, Wilson intervals | your code | the same code, with enough clips for your target rate |
| Splice fraction, clip length | experiment | the same |
| Message bits, attribution at N = 10/100/1000 | experiment | the same |
| Audible quality change | only the level ratio is logged | a listening test or an agreed metric |
| Consent record | code and tests | review by legal and by the voice owner |

## Run

```bash
cd 10-codec-language-model-tts/labs/lab-d-consent-watermark
python -m pytest tests -q
python experiments/run_audit.py     # writes results/<stamp>-audit/ (about 15 s)
```

## Submit

`report.md`, your `starter/`, and the `results/` directories you cite.
