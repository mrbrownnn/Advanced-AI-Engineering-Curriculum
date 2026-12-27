# LAB B — Instructor / BREAK Key

Open only after submitting the lab report.

## Planted bug

`starter/bugged_engine.py` passes `packet` to the sampler as its history. `packet` is the
output buffer. It is emptied each time 15 codes are sent, so the look-back window restarts at
every packet boundary. At the first code of a packet the rule sees no history and cannot
fire. The settings, guards, random numbers and counters are all correct.

Reference sampler, `copy` = 0.3, 60 sentences per class, same seeds:

| | normal, bugged | normal, fixed | long, bugged | long, fixed |
|---|---|---|---|---|
| utterances that differ from the reference loop | 59 | 0 | 60 | 0 |
| code equals the one before it, first position of a packet | 0.33 | 0.12 | 0.33 | 0.09 |
| trigger rate | 0.657 | 0.714 | 0.637 | 0.706 |
| duration ratio | 0.93 | 0.89 | 0.94 | 0.92 |
| WER | 0.042 | 0.056 | 0.050 | 0.055 |

The averages look fine; WER is even slightly lower. The first differing step is a multiple of
15 in 49 of 59 and 53 of 60 utterances, and at most 3 steps after one in the others.
Shortest route: replay one seed on both paths, take the first differing index, repeat for ten
seeds. Fix: keep a window of the last `win` codes that is separate from the output buffer.
Using `packet[-win:]` is not a fix.

## Experiment 1: the two rules (exact probabilities, same states)

| tau | Phase | Trigger, port / paper | Same code again after a trigger, port / paper | Steps that differ |
|---|---|---|---|---|
| 0.1 | steps 0-9 | 0.639 / 0.674 | 0 / 0.41 | 8.6% |
| 0.1 | later | 0.716 / 0.716 | 0 / 0.40 | 0% |
| 0.15 | steps 0-9 | 0.126 / 0.674 | 0 / 0.41 | 87.2% |
| 0.15 | later | 0.167 / 0.716 | 0 / 0.40 | 94.7% |

- "Trigger identically at 10 and 0.1" holds after step 10, and holds everywhere if the paper's
  window leaves out the prompt. With prompt codes in the window, as the paper defines it, the
  first ten steps can differ. Taken literally, the hypothesis is false for early steps.
- "Differ in repeat probability after a trigger" holds. The zero follows from the port's
  mask; the 0.40 depends on the toy distribution.
- At 0.15 the paper still needs $m \ge 1$ and the port needs $m \ge 2$, so the paper rows of
  experiment 2 are identical for both thresholds.
- RAS fires on more than half of all steps, also with `copy` = 0. Firing is normal here, not
  an alarm.

## Experiment 2: paths (simulation, 24 sentences per cell)

`max_len` hit rate, and duration ratio in brackets:

| Class, `copy` | Port RAS | Paper RAS | Nucleus, no RAS | Engine top-k, no RAS |
|---|---|---|---|---|
| normal, 0 | 0% (0.88) | 0% (0.96) | 0% (1.20) | 0% (1.05) |
| normal, 0.15 | 0% (0.89) | 0% (1.11) | 0% (1.66) | 0% (1.20) |
| normal, 0.3 | 0% (0.91) | 4% (1.95) | 100% (4.00) | 8% (2.07) |
| normal, 0.45 | 0% (0.97) | 88% (3.74) | 100% (4.00) | 96% (3.94) |
| long, 0.3 | 0% (0.92) | 4% (2.25) | 100% (4.00) | 8% (2.44) |

**Hypothesis: mixed.**

- More `max_len` hits without RAS: yes when `copy` is 0.3 or more, no at 0 and 0.15. At 0.3
  the engine path's 95% interval against the port still includes 0 for normal sentences
  (+0.00 to +0.21); the duration ratio separates the paths much more clearly. This follows
  from the assumed `copy`, so it is not evidence about a real model.
- A higher rate of repeated word n-grams without RAS: **no.** Only one
  cell is higher for the engine path (0.04 against 0, one sentence of 24). The
  toy fails by holding one sound. The recogniser merges a held sound into one word, so a
  transcript metric cannot see it. The port even has slightly more excess 2-grams in some
  cells, because a forced change can produce a code of an earlier word and move the position
  back.
- At `copy` = 0.3 on normal sentences WER is 0.04 for the port and 0.04 for the engine without
  RAS, while the engine speaks twice as long. This is the pattern of Incident 10.1: flat WER,
  long outputs. Duration ratio and `max_len` hits by path are the alarms.
- The nucleus path without RAS is worse than top-k without RAS. Dropping the tail removes the
  only escape from a held code. Comparing only "port" with "engine top-k" would mix the two
  effects.
- RAS is not free. At `copy` = 0 the port deletes words (0.17 per normal sentence, 1.00 per
  long one) and shortens speech; nucleus sampling alone makes no errors there.
- EOS unmasked: more deletions (0.71 against 0.17 for normal sentences at `copy` = 0), because
  EOS can win too early. In the `numbers` class `max_len` hits fall (79% to 71%) while deletions
  grow (1.62 to 2.12): the length alarm improves because sentences are cut short.
- `numbers`: a text token is read as five words of five frames, 25 codes, and the guard allows
  20. 71% to 100% of outputs hit `max_len` on every path, and the ratio stops at 0.80. Fix the
  guard's unit: count normalised words or phonemes, not digit tokens.
