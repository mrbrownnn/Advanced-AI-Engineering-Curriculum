# LAB C — Instructor / BREAK Key

Open only after submitting the lab report. This lab has no planted bug (that one is in LAB D).
All numbers: toy models, 500 synthetic scenes, reference implementation.

## Labels (`run_labels.py`)

| Split | file | rows (yes / no) | best constant | recall ceiling |
|---|---|---|---|---|
| random | original | 2868 (1434 / 1434) | 0.500 | 0.895 |
| random | corrected | 2616 (1154 / 1462) | 0.559 | |
| popular | corrected | 2618 (1172 / 1446) | 0.552 | 0.898 |
| adversarial | corrected | 2623 (1222 / 1401) | 0.534 | 0.898 |
| any | short copy | 2770 (1434 / 1336) | 0.518 | |

The ceiling follows from the 9% wrong "yes" labels that the generator puts in. It is an input, not a finding.

Accuracy and rank (rank by accuracy / by F1):

| Model | popular, original | popular, corrected | adversarial, original | adversarial, corrected |
|---|---|---|---|---|
| base | 0.844 (1 / 1) | 0.918 (2 / 1) | 0.758 (2 / 2) | 0.844 (2 / 2) |
| early | 0.793 (4 / 4) | 0.858 (4 / 4) | 0.656 (4 / 4) | 0.733 (4 / 4) |
| base, Yes +1 | 0.834 (3 / 2) | 0.899 (3 / 3) | 0.675 (3 / 3) | 0.751 (3 / 3) |
| base, Yes -1 | 0.839 (2 / 3) | 0.920 (1 / 2) | 0.794 (1 / 1) | 0.887 (1 / 1) |

- Corrected labels favour the model that says "yes" less. Many "yes" labels were wrong or unclear, so fewer true positives exist to find.
  On popular, base and "Yes -1" change places in accuracy.
- That rank change is not defensible: the paired gap is +0.005 [-0.004, 0.013] on the original labels and -0.002 [-0.011, 0.006]
  on the corrected ones. On random the gap shrinks from +0.014 [0.006, 0.022] to +0.007 [-0.000, 0.015]. Direction yes, new winner no.
- **Break, short copy:** on popular it gives "Yes +1" rank 1 in F1 (0.842 against 0.840) and rank 2 in accuracy. Removing "no" rows helps yes-leaning models.

## Prior (`run_prior.py`), adversarial split, constant answer 0.500

| Condition | Acc | Y | rho_retain | retained above constant, 95% interval |
|---|---|---|---|---|
| full | 0.816 | 0.546 | 1 | 1 |
| 50% of tokens dropped | 0.700 | 0.435 | 0.858 | 0.63 [0.58, 0.68] |
| 75% of tokens dropped | 0.632 | 0.326 | 0.775 | 0.42 [0.37, 0.47] |
| noise step 500 | 0.745 | 0.589 | 0.913 | 0.78 [0.74, 0.82] |
| noise step 999 | 0.546 | 0.539 | 0.669 | 0.14 [0.09, 0.19] |
| zero image | 0.513 | 0.154 | 0.629 | 0.04 [0.00, 0.08] |
| white image | 0.493 | 0.755 | 0.604 | -0.02 [-0.08, 0.03] |
| no image tokens | 0.504 | 0.241 | 0.618 | 0.01 [-0.04, 0.06] |

**First part of the hypothesis: not supported here.** The blind controls retain nothing above the constant answer, and 75% dropped
retains 42%, which is not "most". Only the mild noise does. The reason is in the setup: the questions name one object and the splits are balanced, so text
alone carries little information, and one toy object lives in just two tokens. A real encoder spreads an object over many tokens.
Look at rho_retain next to it: 0.62 to 0.78 sounds like MIRAGE's 70-80%, and here it means almost nothing, because a constant answer already has 0.61.

**Second part: also not supported.** With the zero image as control, FN agree with the blind answer in 87% of cases and FP in 26%:
the reverse of the hypothesis. But the blind model says "no" to 85% of the questions. Against the base rates (FN 0.83, FP 0.14) both
excesses are small. With the white image, which makes the model say "yes", the raw order turns around (FP 0.70, FN 0.27), and FP is even below its base rate (0.76).
Raw agreement measures the yes-ratio of the control.

## Conflict images (colour questions, 500 per slice)

| | normal | conflict |
|---|---|---|
| accuracy, full image | 0.978 | 0.632 |
| accuracy, 75% of tokens dropped | 0.750 | 0.318 |
| accuracy, no image tokens | 1.000 | 0.000 |
| O, blind = no image tokens | 0 (11 errors) | 0.359 (184 errors) |
| O, blind = zero image | 0 | 0.179 |

The 1.000 and 0.000 are by construction: normal items are those with the typical colour, and the toy knows the typical colours perfectly.
O = 0 on normal items is also forced, since the prior answer is right there. The information is in the gap 0.978 → 0.632 and in O.

- When evidence gets weaker, the prior takes over: O rises from 0.359 (full) to 0.519 (75% dropped) and 0.724 (noise step 999).
- 64% of the wrong answers are *not* the prior. 84% of all wrong answers are the colour of another object in the image: a binding error. (The two groups overlap.)
  Suppressing the prior would not repair those.

**Break, blank images.** The zero, white and black images give broken text ("a traffic light, a traffic light, ...") and different yes-ratios (0.15, 0.76, 0.45).
They are unusual images, not missing ones. Without image tokens the model writes a fluent description of a street it never saw. That is the
language prior. Using the zero image halves the measured override rate.

## Mutations tried

Order-dependent hash, hash without labels, hash that ignores duplicates, 0.5 as the floor, ceiling over all rows or with ambiguous rows, retention without
the constant, override over all items, agreement over all rows, wrong base rates, wrong tie rule: each fails a test. The first version of the tests missed a base rate
taken over both labels; the test data were changed.
