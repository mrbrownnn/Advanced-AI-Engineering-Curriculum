# LAB C — Instructor Key

Open only after submitting the lab report. No planted bug in this lab.

Toy network on synthetic features, one training seed. These are not results for pyannote.

## Frame DER by overlap depth

| Test set, system | DER | Depth 1 | Depth 2 | Depth 3+ | Overlap (2+) | Miss at 3+ / floor for m = 2 |
|---|---|---|---|---|---|---|
| 3 speakers, multi-label t = 0.2 | 0.452 | 0.760 | 0.331 | 0.114 | 0.276 | 0.34 |
| 3 speakers, multi-label t = 0.5 | 0.345 | 0.339 | 0.335 | 0.370 | 0.344 | 1.11 |
| 3 speakers, multi-label t = 0.9 | 0.552 | 0.407 | 0.610 | 0.684 | 0.629 | 2.05 |
| 3 speakers, powerset m = 2 | 0.323 | 0.305 | 0.305 | 0.395 | 0.328 | 1.18 |
| 3 speakers, powerset m = 3 | 0.308 | 0.265 | 0.315 | 0.362 | 0.327 | 1.09 |
| 4 speakers, multi-label t = 0.5 | 0.407 | 0.399 | 0.392 | 0.422 | 0.407 | 1.06 |
| 4 speakers, powerset m = 2 | 0.407 | 0.389 | 0.360 | 0.459 | 0.408 | 1.16 |
| 4 speakers, powerset m = 3 | 0.391 | 0.389 | 0.359 | 0.422 | 0.390 | 1.06 |

Floors for m = 2: 1105 speaker frames (3 speakers) and 3925 (4 speakers). For m = 3: 0 and 572.

**Threshold part of the hypothesis: held, partly by construction.** The multi-label overlap DER
runs from 0.276 to 0.629 over thresholds. Powerset decoding has no threshold. The part that could
have failed is quality: total DER is 0.323 against 0.345 for the best threshold. But on overlap
frames alone the best thresholds (0.2 and 0.3) beat powerset, 0.276 against 0.328. They pay for it at depth 1.
Powerset removes the knob. It also removes the choice that the knob gave you.

**Floor part: did not hold.** The m = 2 miss is 18% above the floor (3 speakers) and 16% above
(4 speakers), outside the 10% band. The floor is a lower bound. A model reaches it only if it
outputs a pair on *every* deep frame, and this one sometimes outputs a single speaker.

**The control changes the story.** The m = 3 model can name three speakers and has a floor of 0
in the 3-speaker set. It still misses 1.09 times the m = 2 floor. So in this toy the class
limit is not what loses the third speaker. The network rarely dares to say three, since only 6.9% of
frames look like that. Raising m alone would not repair it.

## Expected answers

- The m = 2 model cannot go below 1.0. The multi-label model can: it has no limit per frame.
- Four speakers: the third row of slots does not exist, so a fourth voice is confusion when it is
  alone (it takes someone's slot) and miss when three others are active.
- A `min` per frame lets the slots swap in mid-chunk at no cost. The loss falls, and confusion rises
  because the scorer allows one mapping per chunk. `test_assignment_is_per_chunk` catches it.
- With one seed, the gaps between 0.308 and 0.323 are not evidence.
