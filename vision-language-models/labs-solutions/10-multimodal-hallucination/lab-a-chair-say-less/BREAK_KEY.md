# LAB A — Instructor / BREAK Key

Open only after submitting the lab report. This lab has no planted bug (that one is in LAB D).
All numbers: toy model `base`, 500 synthetic scenes, reference implementation.

## Reference table (union ground truth unless said otherwise)

| Setting | mentions | CHAIR_i | CHAIR_s | CHAIR_s, segments only | CHAIR_s, true scene | object recall |
|---|---|---|---|---|---|---|
| detail, 12 tokens | 1.00 | 0.062 | 0.062 | 0.162 | 0.014 | 0.26 |
| detail, 16 tokens | 3.00 | 0.141 | 0.344 | 0.520 | 0.240 | 0.71 |
| detail, 20 tokens | 4.00 | 0.158 | 0.432 | 0.596 | 0.332 | 0.78 |
| detail, 48 tokens | 5.65 | 0.158 | 0.450 | 0.608 | 0.350 | 0.80 |
| brief prompt | 2.00 | 0.084 | 0.160 | 0.338 | 0.068 | 0.50 |
| detail, sampled | 5.73 | 0.269 | 0.720 | 0.810 | 0.676 | 0.72 |
| brief prompt, sampled | 2.00 | 0.252 | 0.442 | 0.570 | 0.374 | 0.41 |

| Change of CHAIR_s | raw, 95% interval | matched mentions |
|---|---|---|
| detail 48 → 16 tokens | -0.106 [-0.130, -0.080] | 0 exactly |
| detail → brief prompt | -0.290 [-0.332, -0.252] | -0.008 [-0.031, +0.012] |
| the same, sampled | -0.278 [-0.332, -0.226] | -0.004 [-0.060, +0.058] |

**Hypothesis: held here.** Shorter settings lower CHAIR_s and mentions together, and at matched mentions
nothing measurable is left. The price is recall: 0.80 of the objects are named by the long caption, 0.50 by the brief one.

What follows by construction and what does not:

- For the token cap under greedy decoding, the short caption is a prefix of the long one. The matched gap is
  zero by definition. It is a check of `match_mentions`, not evidence.
- The brief prompt gives different captions, so its matched gap could have been anything.
- Training captions list objects in random order. The model still names its safest objects first, because greedy
  decoding picks the most probable one. So early mentions are more reliable, and that is learned, not programmed.
- CHAIR_i also falls with length here (0.158 to 0.084). In the worked example of Lesson 10.1 it rises. Both can happen.

## Breaks

1. **Segments only.** CHAIR_s rises from 0.450 to 0.608 for the same captions. None of it is the model's fault.
   Even with the union, 138 of 448 flags in the detailed captions name an object that was in the scene. The size
   follows from the annotation miss rates that the generator uses; only the direction transfers.
2. **"mug" on the line of "bowl".** CHAIR_s moves from 0.450 to 0.456, which nobody would notice. The audit shows
   it: "mug" goes from 4 flags in 100 mentions to 24 in 100. The effect stays small because the reference captions
   are read with the same wrong table, so the error is partly in the ground truth too. Judge the flag *rate* of a word
   against its own history; the raw top of the list ("bench" 49, "book" 37, "car" 36) does not change.
3. **No vocabulary object.** CHAIR_s is 0, CHAIR_i is undefined. The reference script divides by zero; the port
   returns `None`. Reporting 0.0 would make a mute model the best model.

## Expected answers

- CHAIR does not see the wrong colours in the last sentences ("the car is blue"), and does not see the scenery
  words. "window", "lamp", "sidewalk" and "tree" are outside the vocabulary.
- A repeated mention ("the bus is white" after "there is a bus") adds to both counts. Counted once per object,
  CHAIR_i of the detailed caption is 0.171 instead of 0.158: here the repeats favour objects that are really there.

## Mutations tried

Ignoring sentence borders, one-word names first, not consuming both words, case-sensitive matching, ignoring
`unique`, dividing CHAIR_s by captions with mentions only, 0.0 for no mentions, an audit per category, matching to
one side only, keeping the last mentions: each fails at least one test.

## How the toy model was chosen

The image encoder, the mix of training texts and the number of steps were changed several times until the captions were fluent and
rarely repeated one object. CHAIR and POPE values of these trial models were visible while choosing. The matched comparison was
written afterwards, and nothing was changed after it ran.
