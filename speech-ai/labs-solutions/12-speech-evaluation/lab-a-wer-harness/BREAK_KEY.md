# LAB A — Instructor / BREAK Key

Open only after submitting the lab report. This lab has no planted bug. All transcripts
are simulated; none of these numbers describes a real recogniser.

## Hypothesis: depends on the output style, not on the numbers in the audio

`run_sensitivity.py`, 300 utterances per cell. "Exceeds" means that the change caused by the
normalizer lies outside the paired 95% interval of one model-size step.

| Output style | Format share | small WER: default / standardize / whisper_style | small to medium, whisper_style | Exceeds |
|---|---|---|---|---|
| verbatim | 0 | 0.119 / 0.119 / 0.119 | -0.027 [-0.043, -0.012] | 0 of 4 |
| verbatim | 0.25 | 0.125 / 0.125 / 0.117 | -0.020 [-0.035, -0.006] | 0 of 4 |
| verbatim | 1 | 0.149 / 0.147 / 0.126 | -0.029 [-0.043, -0.015] | 0 of 4 |
| written | 0 | 0.335 / 0.226 / 0.119 | -0.027 [-0.043, -0.012] | 4 of 4 |
| written | 0.25 | 0.390 / 0.287 / 0.140 | -0.023 [-0.037, -0.009] | 4 of 4 |
| written | 1 | 0.512 / 0.411 / 0.180 | -0.029 [-0.042, -0.016] | 4 of 4 |

- **Falsified for verbatim output**, even when every utterance has numbers, contractions or
  fillers. The largest change is -0.021 (small, share 1), and the interval reaches -0.043.
- **Held for written output**, but already at share 0. One capital letter and one full stop
  per utterance cost about 0.11 each. The hypothesis names numeric audio as the cause. Here the
  cause is a mismatch of writing style between reference and hypothesis; numbers add to it.
- These sizes follow from the assumed styles. A capital and a full stop are two errors per
  utterance by construction, so a longer utterance would show a smaller change.
- WER does not reach zero under `whisper_style`: real errors remain, and also pairs such as
  `o k` against `OK`.

## BREAK observations

| Pair | default | whisper_style | Why |
|---|---|---|---|
| `it's 5 pm.` / `it is five p m` | 1.67 | 0.50 | `p m` is not joined |
| `it's 5 pm.` / `it is five pm` | 1.33 | 0.00 | |
| `o k` / `OK` | 1.00 | 1.00 | `o` becomes `0`; the hypothesis stays `ok` |
| `um I paid $20 [noise]` / `I paid twenty dollars` | 0.60 | 0.00 | filler, tag and number removed |

Hindi, 200 lines of 6 words, every error a wrong or added vowel sign:

| Metric | Rate | Reference words |
|---|---|---|
| raw WER | 0.142 | 1200 |
| WER after the English normalizer | **0.000** | 1200 -> 1868 |
| raw CER, spaces counted / not counted | 0.030 / 0.036 | |

The English normalizer scores 124 wrong lines as perfect. It also changes the denominator.

Silent clips, 200 speech clips and 40 silent ones: WER on speech is 0.071 at every
hallucination rate. If every silent clip gets a phrase, 136 words are inserted. Pooling them
gives 0.141, dropping them gives 0.071 and hides the failure, and jiwer's N = 0 rule on the
silent slice returns 136. The right report has both the WER on speech and
"40 empty references, 136 inserted words".

## Common wrong implementations

- Deciding "empty" on the raw reference. `[noise]` and `um` have raw tokens but none after
  normalization, so their insertions enter the pooled WER or vanish.
- Dividing normalized errors by the raw reference length. Check H + S + D = N.
- Drawing separate bootstrap indices for the two systems. The interval gets too wide.
- Testing category M before Mn, so that a deleted mark becomes a space (`cafe ` for `café`).
