# LAB D — Instructor / BREAK Key

Open only after submitting the lab report. This lab has no planted bug; the module's
planted bug is in LAB B.

All numbers: synthetic sound and a toy correlator watermark. They say nothing about AudioSeal.

## Clean clips (5 s; even seeds calibrate, odd seeds test)

Calibrated fraction for a 1% target: 0.008, which is one flagged frame of 124. All three rules
gave 0 of 40 false positives in every slice. Wilson interval per slice: [0.00, 0.09]; for all
160 clips together the upper end is 0.02. So the data do not show that the 1% target is met.
That needs about 400 clean clips without a false positive (upper end about 0.01).

## Edits (20 clips per cell, detection rate)

| Edit | alpha 1: fraction > 0.5 / calibrated / region | alpha 0.5: same | Bits, alpha 1 |
|---|---|---|---|
| none, gain, highpass 500 Hz | 100 / 100 / 100% | 10 / 100 / 100% | 1.00 |
| highpass 3 kHz | 100 / 100 / 100% | 50 / 100 / 100% | 1.00 |
| white noise 20 dB | 100 / 100 / 100% | 0 / 100 / 85% | 1.00 |
| white noise 10 dB | 45 / 100 / 100% | 0 / 100 / 15% | 1.00 |
| resample 16-24-16 | 100 / 100 / 100% | 0 / 100 / 100% | 1.00 |
| speed 1.02 | 0 / 70 / 0% | 0 / 25 / 0% | 0.58 |
| codec keeps 20% | 0 / 70 / 0% | 0 / 0 / 0% | 0.97 |
| lowpass 3 kHz | 0 / 0 / 0% | 0 / 0 / 0% | 0.91 |
| codec keeps 5% | 0 / 0 / 0% | 0 / 0 / 0% | 0.50 |

Watermark level against the signal: about -21 dB at alpha 1 and -27 dB at 0.5. Nobody
listened to it; do not call it inaudible.

**Hypothesis: false in this toy, in both parts.**

- No slice had a false positive at the default rule. The Wilson interval still allows up to 9%
  per slice, so "zero in 40" is not "zero".
- Highpass is harmless and white noise is mild. The weakest edits are lowpass, a 2% speed
  change, and the codec. The mechanism explains it. The toy pattern is found mostly in high
  frequencies, where the voice is weak: highpass keeps them, lowpass and the codec remove
  them. Correlation needs exact timing, so a small speed change destroys it. AudioSeal is
  trained, and its Table 3 has another order. A robustness table belongs to one detector.
- The outcome depends on two settings in `toy_seal.py`. In the first draft the watermark was
  about 10 dB weaker and the flag threshold was 4 standard deviations. Then even unedited
  clips were mostly missed at alpha 1. Both were changed once to get a usable baseline.

## Splices (alpha 1, in 10 s of clean sound)

| Marked piece | fraction > 0.5 | calibrated | region | Median overlap of region with truth |
|---|---|---|---|---|
| 0.5 s | 0% | 100% | 100% | 0.88 |
| 1 s | 0% | 100% | 100% | 0.96 |
| 2 s | 0% | 100% | 100% | 0.98 |
| 5 s | 25% | 100% | 100% | 0.99 |

The default rule misses every splice up to 2 s and most at 5 s. The region rule also says where.
The calibrated fraction finds more edited clips than the region rule, but it depends on
clip length: 0.008 allows 1 frame in 5 s and 12 in 60 s, enough to hide a 0.4 s piece.

## Attribution (440 edited clips, both alphas; 260 of them pass the region rule)

| Registered IDs | Wrong bits allowed | Clips | Correct | Wrong ID | Chance match of a random message |
|---|---|---|---|---|---|
| 10 | 0 | every | 299 | 0 | 0.000 |
| 100 | 2 | every | 317 | 18 | 0.189 |
| 1000 | 0 | every | 269 | 1 | 0.015 |
| 1000 | 2 | every | 280 | 58 | 0.877 |
| 1000 | 2 | detected only | 234 | 0 | 0.877 |

- Decoding always returns 16 bits. Without the detection gate, a tolerance of 2 bits and 1000
  IDs names a wrong customer 58 times. With the gate it did so 0 times in 260.
- At N = 1000 correct answers fall even with 0 tolerated bits (299 to 269). The registry was
  drawn at random and id925 has
  the same message as id3, one of the ten real ones. The tie rule then
  refuses to answer. Among 1000 random 16-bit messages about 7.6 equal pairs are expected.
  Assign messages; do not draw them.
- The chance formula assumes random messages. After a mild edit the bits are not random, so
  it is a bound for unmarked or destroyed clips, not an error rate for all clips.

## Consent

Expected fields and the misuse each one stops: voice ID (a "voice" in general), verified owner
(someone else signs), products and languages (use beyond the agreement), expiry and revocation
(use after the end), prompt hash (another recording under the same consent), message (audio
that cannot be traced).

Two mistakes are common. The first is one consent check at the start: a voice owner can revoke
while the job waits, so the gate checks again at delivery with a new clock reading. The second
is to log only releases: refusals are the evidence of attempted misuse.

A negative result means "our mark was not found". It does not mean that the clip is human or
that it was made by someone else. The detector or its key must stay on the server: whoever
holds it can test changes until the mark disappears, or forge it.

## BREAK 4: flag threshold at 2 standard deviations (40 clean clips per slice)

The mean flagged fraction rises to 0.013 (vowels), 0.015 (whisper) and 0.009 (hum); tones stay
at 0. No clip passes 0.5 and no region appears. Only the calibrated fraction rule must be
calibrated again.
