# LAB A — Instructor / BREAK Key

Open only after submitting the lab report. No planted bug in this lab. All numbers come from toy
checkpoints on drawn shapes.

## Prompt sources (reference run, 2000 images)

| Top-1 | Checkpoint a | Checkpoint b |
|---|---|---|
| bare label | 0.656 | 0.672 |
| one template | 0.665 | 0.667 |
| 7 templates, embedding space | 0.662 | 0.662 |
| 7 templates, no re-normalization | 0.657 | 0.661 |
| 7 templates, probability space | 0.657 | 0.661 |
| descriptors, hand-written | 0.680 | 0.678 |
| random descriptors, 10 draws | 0.579 to 0.659 | 0.602 to 0.642 |
| the 7 templates one at a time | 0.622 to 0.677 | 0.612 to 0.695 |

| Paired difference | a | b |
|---|---|---|
| 7 templates - one template | -0.004 [-0.009, +0.003] | -0.005 [-0.011, +0.000] |
| one template - bare label | +0.009 [+0.001, +0.018] | -0.005 [-0.011, +0.001] |
| no re-normalization - re-normalized | -0.004 [-0.008, -0.001] | -0.001 [-0.002, +0.000] |
| descriptors - one template | +0.015 [+0.006, +0.024] | +0.011 [+0.003, +0.018] |
| descriptors - random, all 10 draws | +0.021 to +0.102, every interval above 0 | +0.036 to +0.076, every interval above 0 |

**Hypothesis: did not hold here.**

- "The 7-template ensemble beats the single template": no gain on either checkpoint.
- "One template beats the bare label": small gain on a, small loss on b. The interval on a excludes 0, but
  it covers images only. The second checkpoint shows that the sign does not survive a new training seed.
- "Random descriptors land within the interval of the descriptors": no. All 20 comparisons favour the descriptors,
  and random descriptors are also below the single template on both checkpoints.

Why this toy differs from the published reports, as candidates and not as findings:

- About 6% of the single-shape training captions are bare labels, and every template word is in the
  training text. There is little wording noise for an ensemble to average out.
- The hand-written descriptors also occur in training captions, so they are familiar text with a true meaning.
  Two random words after "which is" are unfamiliar text. That favours descriptors by construction. A learner
  who says this should get full marks. A fairer test uses descriptors that never occurred in training.
- One single template, "a photo of the small {}", beats the ensemble on both checkpoints. The test shapes
  are small, so the template is true. Choosing it after seeing this table would be tuning on the test set.

The three ensemble rules differ by half a point or less. The mean of the 7 unit vectors has length 0.979 to
0.986 for all classes, so the missing normalization changes scores by less than 1%. The worked example in Lesson 4.2
shows a flip because its lengths are chosen (0.985 against 0.999) *and* the two cosines are within 0.01.

## Breaks (checkpoint a, one template, baseline 0.665)

| Condition | Top-1 | Mean max-probability |
|---|---|---|
| scale 10 / 31.4 (trained) / 100 | 0.665 at all three | 0.448 / 0.802 / 0.938 |
| 10 synonyms added | 0.279 | 0.463 |
| same, a synonym counts as correct | 0.662 | |
| squash, no mean/std | 0.114 | 0.625 |
| squash, with mean/std | 0.163 | 0.822 |
| right crop, no mean/std | 0.121 | 0.587 |

- Scale changes only the probabilities.
- With synonyms the encoder is not worse, the label set is ambiguous. Credit for a synonym brings the accuracy back.
- Each half of the wrong transform is enough to bring accuracy near chance (0.10), and the mean max-probability
  stays above 0.58. Confidence does not reveal a wrong transform. The size of this drop is specific to a small
  network that never saw another scale; a real encoder may lose far less.

Tags on 600 test images with two different shapes:

| Rule | Precision | Recall | Images with both tags | Most tags on one image |
|---|---|---|---|---|
| softmax > 0.5 | 0.938 | 0.453 | 0.000 | 1 |
| cosine cut-off per class, fitted on 600 other images | 0.748 | 0.816 | 0.695 | 9 |

Two probabilities above 0.5 cannot sum to 1, so the softmax rule returns at most one tag: recall cannot pass 0.5.
This holds for every model. Cut-offs range from 0.27 to 0.40, so one shared cut-off would treat the classes unequally.

## Author's choices

Noise and size of the test shapes were set by looking only at the accuracy of the single template on other
seeds, with the target of about two thirds. No prompt source was compared for that choice. A pilot on
easy images came before it: there every prompt source was at 0.99, which is why harder images were needed.
On the harder images the comparison was run once and is reported as it came out.
