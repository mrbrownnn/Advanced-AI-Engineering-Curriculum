# LAB D — Instructor / BREAK Key

Open only after submitting the lab report. No planted bug in this lab.

## RNN-T against TDT, greedy, 100 utterances per slice

| Slice | T/U | Calls RNN-T / TDT | Ratio | Mean advance | Bound | WER RNN-T | WER TDT |
|---|---|---|---|---|---|---|---|
| dense | 2.26 | 2394 / 868 | 2.76 | 2.00 | 3.26 | 0.395 [0.359, 0.430] | 0.533 [0.501, 0.567] |
| normal | 4.45 | 4728 / 1394 | 3.39 | 2.84 | 4.90 | 0.148 [0.117, 0.179] | 0.201 [0.172, 0.232] |
| sparse | 12.76 | 11685 / 3121 | 3.74 | 3.51 | 4.31 | 0.150 [0.119, 0.185] | 0.213 [0.176, 0.251] |
| repeated token | 28 | 4065 / 1274 | 3.19 | 3.17 | 4.14 | 0.886 | 0.894 |

T/U uses the RNN-T output length. For repeated tokens it is large only because most tokens are missing.

Times on the reference machine (they move by 20% or more between runs):

| Slice | Decoder time ratio | End to end, encoder x1 / x10 / x100 |
|---|---|---|
| dense | 2.2 | 1.5 / 1.09 / 1.01 |
| normal | 2.2-2.8 | 1.7-1.9 / 1.15 / 1.02 |
| sparse | 3.0 | 2.2 / 1.27 / 1.03 |

**Hypothesis, speed part.**

- Calls drop by about (mean emitted duration) x (1 + U/T): held. The mean duration alone is close only for sparse speech. RNN-T makes T + U calls and TDT about
  T / (mean advance), so the ratio is about (mean advance) x (1 + U/T). In the dense slice that is 2.9 (observed 2.76,
  because the two heads do not emit the same tokens), against a mean advance of 2.00.
- "End to end is smaller and depends on T/U and encoder share": held. That follows from the arithmetic of adding
  a fixed encoder time; the measured part is how small the gain becomes: 3.4 times fewer calls give 2% at encoder x100.

**TDT is less accurate than RNN-T here.** The paper in Lesson 5.5 reports near parity; this toy does not reproduce that.
The extra errors are deletions (normal slice: 0.149 against 0.088). The wrong-head experiment locates the cause: the same
TDT head with its durations ignored reaches WER 0.14. The tokens are fine; jumps pass over onsets. A likely reason
is the training: single-path cross-entropy never shows the decoder a frame reached by a wrong jump. The test for that
is to train with the sum over alignments.

## Breaks

- **Repeated tokens**: both heads delete almost everything (deletions 0.86 and 0.88). TDT does not help here, unlike the
  repeated-digits result quoted in Lesson 5.5. Only 4% of the training bigrams are repeats, so both heads learned
  "same sound, same token". This toy cannot confirm or refute the published result.
- **Batching** (96 utterances of mixed slices, batched joint calls, RNN-T / TDT):

| Batch | Own clocks | Shared clock |
|---|---|---|
| 1 | 6060 / 1726 = 3.51 | 3.51 |
| 4 | 2730 / 739 = 3.69 | 3114 / 1238 = 2.52 |
| 16 | 973 / 259 = 3.76 | 1287 / 646 = 1.99 |
| 32 | 524 / 139 = 3.77 | 754 / 412 = 1.83 |

  With a shared clock almost every frame is visited because some utterance needs it, and TDT loses half of its advantage.
- **TDT joint in an RNN-T decoder** (26 logits in a 21-wide path):

| Adapter | Result |
|---|---|
| none | ValueError |
| last 21 logits, last one read as blank | WER 20: obvious garbage |
| all 26, durations read as tokens | WER 0.94 |
| first 21 logits | **WER 0.14, no error, and no speed-up** |

  The last row is the quiet one: accuracy looks good, and only the count of joint calls shows that TDT is not running.
  For a real 1024-piece NeMo checkpoint the widths are 1030 and 1025. That load was not run here.

## Fusion (dev 40, target test 120, source test 60 utterances, beam 4)

| Chosen on dev | (lambda, mu, bonus) | Target WER | S / I / D | Term recall | Source WER |
|---|---|---|---|---|---|
| no LM | (0, 0, 0) | 0.341 [0.320, 0.364] | 0.082 / 0.018 / 0.242 | 0.169 | 0.113 |
| shallow fusion | (0, 0, 0) | same | same | 0.169 | 0.113 |
| shallow fusion + bonus | (0.6, 0, 2.0) | 0.244 [0.221, 0.267] | 0.067 / 0.059 / 0.117 | 0.568 | 0.142 |
| ILME | (0.6, 0.4, 0) | 0.246 [0.222, 0.271] | 0.059 / 0.030 / 0.157 | 0.615 | 0.172 |

| Paired, target test | WER | Term recall |
|---|---|---|
| ILME - shallow fusion | -0.095 [-0.119, -0.071] | +0.446 [+0.393, +0.502] |
| ILME - (shallow fusion + bonus) | +0.002 [-0.023, +0.027] | +0.047 [-0.014, +0.100] |

**Hypothesis, fusion part: held as written, but not for the stated reason.** ILME beats plain shallow fusion by a wide margin.
Plain shallow fusion is a weak baseline: every token adds a negative LM score, so the search deletes tokens (dev
deletions rise from 0.257 to 0.509 as lambda goes from 0 to 0.6), and dev picks lambda = 0. Subtracting a negative
internal score pays the tokens back. A constant bonus that knows nothing about the source domain does the same, and
then neither interval excludes zero. The evidence supports "fusion needs length compensation". It does not
show a separate benefit of removing the source prior, although the recall difference points that way.

- Both fused systems are worse than no LM on the source domain (0.142 and 0.172 against 0.113). Weights need a domain switch.
- Beam 1 / 2 / 8 with ILME weights on the first 60 target utterances: WER 0.337 / 0.265 / 0.230. The weights were tuned at beam 4.
- The target domain is five fixed three-token terms, and the external LM saw all of them. New real terms are harder.
