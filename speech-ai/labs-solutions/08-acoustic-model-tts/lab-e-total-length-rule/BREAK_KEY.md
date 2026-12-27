# LAB E — Instructor / BREAK Key

Open only after submitting the lab report. This lab has no planted bug; the module's is in LAB C.
Natural length comes from the assumed rates in `speech_world.py`, not from recordings.

## Reference run (60 requests per case)

Median of generated over natural length:

| Slice | Case | Pinned rule | Slowdown removed | Syllable rule |
|---|---|---|---|---|
| under 10 bytes | en->en | 1.73 | 0.51 | 0.96 |
| under 10 bytes | zh->zh | 2.37 | 0.70 | 0.99 |
| under 10 bytes | en->zh | 1.86 | 0.55 | 0.97 |
| under 10 bytes | zh->en | 2.20 | 0.64 | 0.99 |
| same script | en->en, 4 / 12 / 40 syllables | 0.81 / 0.94 / 1.00 | same as pinned | 0.98 / 1.01 / 1.01 |
| same script | zh->zh, 12 / 40 | 0.98 / 1.00 | same | 1.00 / 0.99 |
| cross-script | en->zh, 12 / 40 | 0.82 / 0.81 | same | 0.99 / 0.99 |
| cross-script | zh->en, 12 / 40 | 1.17 / 1.24 | same | 1.02 / 1.00 |

Mean |log2 ratio| by slice: pinned 1.02 (short), 0.27 (cross-script), 0.14 (same script); syllable rule
0.09, 0.06, 0.06.

**Hypothesis: held under these assumptions.** Short replies are far worst. The cross-script part depends
on the assumed Chinese rate:

| Assumed Chinese s/syllable | Pinned, en->zh / zh->en | Syllable rule with a fixed 0.21 |
|---|---|---|
| 0.15 | 1.10 / 0.90 | 1.35 / 0.73 |
| 0.21 | 0.82 / 1.25 | 0.98 / 1.01 |
| 0.27 | 0.64 / 1.60 | 0.77 / 1.31 |

At 0.15 the direction flips and the byte rule is closer than the syllable rule. A report that says
"Chinese is always rushed" or "syllables are always better" is not supported.

The syllable rule is close to perfect in the main table partly by construction: it has the same form as the
assumed world and the same constants. Its remaining error comes from syllable miscounts, jitter in the
prompt, and truncation.

## BREAK answers

1. With 468 prompt frames and 40 bytes: "Yes." 156 frames (1.66 s); "OK" int(11.7 * 2 / 0.3) = 78 frames
   (0.83 s); three Chinese characters are 9 bytes, still under 10, so int(11.7 * 9 / 0.3) = 351 frames
   (3.74 s). A tenth byte removes the slowdown: 117 frames. The length falls by two thirds when the text
   grows by one byte.
2. No. Removing it replaces 1.73 by 0.51: from too long to too short. The mean error of the slice only falls
   from 1.02 to 0.85. A one-word reply has edge silence and a long final syllable that a proportional rule
   cannot see. The slowdown is a crude patch for a real problem.
3. None. Half the transcript missing gives 1.94 (pinned) and 1.85 (syllable). An extra sentence gives 0.61
   and 0.68. Both rules read the prompt's rate from the transcript. Check the prompt's own syllables per
   second before use and reject prompts outside a plausible range.
4. See the sweep: at 0.15 s it is worse in both directions (1.35 / 0.73 against 1.10 / 0.90).
