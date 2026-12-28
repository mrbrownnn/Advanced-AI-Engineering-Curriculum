# LAB C — Instructor / BREAK Key

Open only after submitting the lab report. No planted bug in this lab. All encoder numbers come from toy
checkpoints on drawn shapes.

## Probes (reference run, 600 items per type, chance 0.5)

| Probe | Encoder a | Encoder b | Text-only LM | a, other image |
|---|---|---|---|---|
| swap_order | 0.542 [0.502, 0.581] | 0.600 [0.560, 0.638] | 0.495 | 0.477 |
| swap_attribute | 0.603 [0.564, 0.642] | 0.638 [0.599, 0.676] | **0.741 [0.704, 0.774]** | 0.432 |
| replace_object | 0.998 | 1.000 | 0.662 | 0.492 |
| replace_attribute | 1.000 | 1.000 | 0.672 | 0.482 |
| replace_relation | 0.597 [0.557, 0.635] | 0.657 [0.618, 0.694] | 0.502 | 0.492 |
| add_object | 0.995 | 0.987 | **1.000** | 0.415 |
| count | 0.663 [0.625, 0.700] | 0.660 [0.621, 0.697] | 0.570 | 0.497 |
| negation | 0.322 [0.286, 0.360] | 0.172 [0.144, 0.204] | 0.493 | 0.505 |
| BREAK: shuffled words | 0.872 | 0.802 | **1.000** | 0.532 |

**Hypothesis: held here, with two corrections.**

- Swaps are near chance (0.54 to 0.64) but above it: only the low end for swap_order on encoder a touches 0.50.
- Replacing an object or a colour is solved. Replacing the *relation* is not (0.60 and 0.66). "Replace probes are well
  above chance" is true for things and false for relations. SugarCrepe's figures in Lesson 4.4 have the same order.
- The text-only model beats chance on swap_attribute, both word replacements, count, and add_object. On swap_attribute it
  beats both encoders. So a model that scored 0.70 there would show nothing about vision.

Why the text-only model wins:

- swap_attribute and the replacements: each shape has a favourite colour. This is a property of the generator,
  chosen in advance because real captions have such priors. Without it the LM would be at chance.
- add_object: the false caption is always longer, and a sum of log-probabilities prefers short text. The probe has a length shortcut.
- shuffled words: word salad is improbable. An encoder score of 0.87 here is not evidence for word order:
  the same encoder gets 0.54 on fluent swaps.

Negation is *below* chance. "no square" scores higher when a square is there. The encoder treats the word as a
mention. About 2% of the training captions contain "no".

Count, by true number (encoder a / LM): two 0.770 / 0.461, three 0.773 / 0.766, four 0.832 / 0.000, five 0.323 / 1.000.
The encoder fails on five, where the only false caption is "four". It leans to "four" over "five" whatever the image
shows, so the high score at four is partly the same bias. The mean of 0.66 hides this.

The other-image column falls to 0.42-0.51 for every fluent probe. Without the right image the encoder has nothing, so its scores do come from the image.
Values below 0.5 show its own text bias.

## Winoground-style items (chance 0.250 / 0.250 / 0.167)

| | Text | Image | Group |
|---|---|---|---|
| swap_order, a / b | 0.218 / 0.320 | 0.083 / 0.162 | 0.043 / 0.097 |
| swap_attribute, a / b | 0.337 / 0.380 | 0.178 / 0.212 | 0.107 / 0.148 |

The image score is below the text score and below chance every time. One of the two images usually scores
higher with both captions. Chance assumes that all orders of the four scores are equally likely; here they are not,
so "below chance" does not mean "worse than guessing at the task".

## Linear head and fine-tune (1000 test scenes, image tower frozen)

| | swap_order | swap_attribute | swap_order, other object first | swap_attribute, "which is" | replace_object | i2t R@1 |
|---|---|---|---|---|---|---|
| a frozen | 0.518 | 0.605 | 0.591 | 0.504 | 0.998 | 0.674 |
| a linear head | 0.592 | 0.745 | 0.594 | 0.476 | 0.996 | 0.688 |
| a text tower tuned | 0.837 | 0.836 | 0.804 | 0.441 | 0.996 | 0.736 |
| b frozen | 0.631 | 0.634 | 0.642 | 0.491 | 0.997 | 0.719 |
| b linear head | 0.748 | 0.792 | 0.694 | 0.468 | 0.995 | 0.734 |
| b text tower tuned | 0.928 | 0.906 | 0.913 | 0.458 | 0.996 | 0.791 |

- The image tower never changed, and tuned text reaches 0.84 to 0.93. So the image vectors already held much of the binding.
- One linear map on the text side recovers part of it (attribute: +0.14 and +0.16). That fits "present but misaligned", for this toy.
- Same generator, other wording: the attribute gain is **gone**. With "a circle which is red and a square which is
  blue" all systems stay between 0.44 and 0.50. The fine-tune learned a sentence pattern, not binding.
- The other order column keeps its gain, but it is the same sentence pattern started from the other object. It is a weak test. Say so.
- R@1 went up, not down, because the retrieval captions use the tuned pattern too.

## Top-2 sets of 40 documents (780 pairs, 3 seeds)

| D | Trained, inner product | Trained, cosine |
|---|---|---|
| 2 | 0.047 | 0.005 |
| 4 | 0.371 | 0.124 |
| 8 | 0.998 | 1.000 |
| 16 | 1.000 | 1.000 |

Constructed on the curve (x, x², x³, x⁴), D = 4: **1.000**, smallest margin 5e-7 after scaling. Stored in float32: 1.000. In float16: 0.790.

- Four dimensions can represent every pair, as the 2k bound in Lesson 4.5 says. Training did not find it. The gap at D = 4 is optimization, not
  dimension. In a draft of this lab 1500 steps instead of 800 gave 0.483, so the share is a property of the training run.
- The exact solution has almost no margin, and half precision already destroys a fifth of it. That is the other side of the argument: LIMIT's bound is about a positive margin.
- Neither result says anything about a trained retriever with 1024 dimensions.

## Author's choices

The colour prior was fixed before the checkpoints were trained. A pilot of the swap and replace probes on these
checkpoints was seen before this lab was written; the checkpoints were not changed afterwards. After the first full run, the training sets and step counts of
experiments 2 and 3 were cut to shorten the run. The conclusions were the same before and after.
