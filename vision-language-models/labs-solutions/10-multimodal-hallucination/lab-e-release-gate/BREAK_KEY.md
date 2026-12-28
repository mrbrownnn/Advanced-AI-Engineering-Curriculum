# LAB E — Instructor / BREAK Key

Open only after submitting the lab report. This lab has no planted bug (that one is in LAB D).
All numbers: toy checkpoints `base` and `tuned`, 500 synthetic scenes, one tuning seed, reference implementation.

## The gate

| Rule | tuned minus base, 95% interval | limit | verdict |
|---|---|---|---|
| CHAIR_s at matched mentions | -0.198 [-0.230, -0.163] | below 0 | pass |
| object recall of captions | -0.071 [-0.083, -0.058] | above -0.02 | fail |
| POPE accuracy minus matched bias, original labels | -0.040 [-0.056, -0.025] | above -0.01 | fail |
| the same, corrected labels | -0.048 [-0.064, -0.033] | above -0.01 | fail |
| yes-ratio | -0.041 [-0.059, -0.023] | above -0.05 | unclear |
| answers unread by the stated-answer parser | +1.000 | below 0.01 | fail |
| blind accuracy | +0.010 [-0.011, +0.028] | below 0.03 | pass |
| text-only accuracy (140 items) | -0.114 [-0.171, -0.064] | above -0.02 | fail |

**Decision: do not ship.** The intervals cover images. They do not cover another tuning run.

## Captions

| Cap | Model | CHAIR_i | CHAIR_s | mentions | distinct objects | recall |
|---|---|---|---|---|---|---|
| 16 | base | 0.129 | 0.336 | 3.00 | 2.93 | 0.735 |
| 16 | tuned | 0.084 | 0.216 | 2.99 | 2.63 | 0.690 |
| 48 | base | 0.135 | 0.448 | 5.59 | 3.38 | 0.805 |
| 48 | tuned | 0.080 | 0.248 | 5.45 | 2.87 | 0.734 |

| Change of CHAIR_s | cap 16 | cap 48 |
|---|---|---|
| raw | -0.120 | -0.200 |
| matched on mentions | -0.120 | -0.198 |
| matched on distinct objects | -0.018 [-0.036, 0.000] | -0.138 [-0.174, -0.104] |

**Hypothesis: the direction held, the mechanism did not, as stated.**

- Length explains almost nothing (0% and 1%). The tuned captions are as long as before. The part "explained by shorter outputs" is refuted here.
- But the tuned model names fewer *different* objects and repeats safe ones ("a kitten and a cat"). Matched on distinct objects, 85% of the
  gain disappears at cap 16 and 31% at cap 48. It says less without getting shorter. A gate that matches only on length, or only on mentions, passes this model.
- Something is left at cap 48, so "smaller but non-zero" is right for the long captions.
- The yes-ratio fell from 0.540 to 0.499 (original labels). Accuracy fell as well (0.764 to 0.746), and the base with a bias to the same yes-ratio reaches 0.786.
  On yes/no questions the tuning lost discrimination. There is no gain to explain.

## Breaks and expected answers

1. **Wrong parser.** The tuned model answers "There is a ..." and "There is no ..." also when one word is asked for. The stated-answer parser reads none of the 2850
   answers: accuracy, F1 and yes-ratio are all 0.000. That is a scoring failure, not a model that is always wrong. The official parser reads both styles. The rule about unread
   answers blocks until somebody has checked the parser on the new style. (With the official parser that rule could never fire, because this parser never abstains.)
2. **"45% less hallucination".** True as a relative number (0.448 to 0.248). It hides: metric and base rate, the ground truth used, recall 0.805 to 0.734, the
   distinct-object comparison, the POPE loss, and arithmetic: text-only accuracy 1.00 to 0.89. A complete sentence: "On 500 images, the share of captions with an
   object outside the annotations fell from 0.45 to 0.25; the captions name 0.5 fewer different objects."
- **a/k is 0.71 and accuracy fell.** The net move is from yes to no. Then a/k is the share of moved answers whose label is *yes*, so above 0.5 is bad. Moves also go both ways
  (225 to yes, 343 to no). Read the flip table: 55 of 225 and 204 of 343 new answers are right.
- The relevant limits are a policy. Changing one after reading the table turns the gate into a description.
- What could change the decision: a second tuning run with text-only data in the mix, and pairs that prefer complete captions over short lists of repeats.

## How the toy checkpoint was chosen

Two earlier tuning recipes were tried. The first (no likelihood term) produced broken answers such as "I visible."; the second (250 steps) answered in full sentences
with accuracy 0.63 on adversarial questions. The shipped recipe adds the likelihood of the preferred text and trains 700 steps. It was kept because its answers are well formed
and its accuracy on adversarial questions was back at about 0.81. That was before the gate was written, but caption and accuracy figures had been seen. The rule on unread answers first used the official parser and was changed because it could not fire.
The comparison on distinct objects was added after the first gate run, when length turned out to explain nothing.

## Mutations tried

Mean of image means in the draws or in the value, twice as many images per draw, swapped sign, items instead of images, a 68% interval, explained and unexplained swapped, verdict from the
value instead of the interval, both boundary cases, only "fail" blocks, an empty gate that ships: each fails a test. The first tests missed the unweighted draws; a case with unequal images was added.
