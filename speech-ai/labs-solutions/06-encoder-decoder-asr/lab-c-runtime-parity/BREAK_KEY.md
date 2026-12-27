# LAB C — Instructor / BREAK Key

Open only after submitting the lab report. No runtime library was executed. Four
configurations run around one simulated decoder, so these numbers are not measurements of
`openai/whisper`, faster-whisper or `transformers`. This lab has no planted bug of its own;
it needs the repaired loop from Lab B.

## Two units, one name (exact, on toy word ids)

First number of repeats that fires:

| Phrase | text > 2.4 | token bytes > 2.4 | token bytes > 1.35 |
|---|---|---|---|
| "thank you" | 6 | 10 | 5 |
| "thanks for watching" | 4 | 7 | 4 |
| "bye" | 9 | 15 | 9 |

- Copying 2.4 to token bytes does not switch the guard off. It misses a band of short loops
  (here 6 to 9 repeats of "thank you") and still catches long ones. Incident 06.1 says that
  2.4 "rarely fires" on token bytes: on these strings that is true only for short loops.
- Against the text decision on 320 test strings: 2.4 differs on 13, 1.35 on 1, and a
  threshold matched on other phrases (1.46) on 1. No ordinary string was flagged. The
  largest ordinary ratio was 2.03 on text and 0.94 on token bytes.
- A real tokenizer splits words into other ids. Repeat the table with it.

## Replay (8 timelines of 20 min, simulated)

| Configuration | Disagreement with reference | WER | Silent insertions | Short replies lost |
|---|---|---|---|---|
| openai default (reference) | 0 | 0.061 | 95 | 15/145 |
| faster sequential, default / aligned | 0.100 / 0.020 | 0.046 / 0.056 | 103 / 89 | 6 / 13 |
| faster batched, default / aligned | 0.101 / 0.117 | 0.043 / 0.065 | 7 / 96 | 31 / 8 |
| transformers, default / aligned | 0.099 / 0.029 | 0.107 / 0.061 | 240 / 102 | 11 / 10 |

**Hypothesis: holds for the two sequential runtimes, fails for the batched one.**

- Sequential: alignment removes 70-80% of the disagreement. What stays comes from the
  assumed 10% of windows that decode differently. That floor is an assumption.
- Batched: alignment does not reduce the gap. Independent chunks have other window
  borders and no previous text, and no parameter changes that. `condition_on_previous_text`
  has no effect there at all, although it is accepted.
- Agreement is not quality. Aligning faster sequential changes beam 5 to greedy: closer to
  the reference and a higher WER.
- Beam size alone closes the whole sequential gap. In `transformers`, no single parameter
  does. Three of the five one-at-a-time rows (temperatures, ratio threshold, logprob
  threshold) equal the default exactly: a tuple without a threshold, or a threshold without
  a tuple, changes nothing. One-at-a-time tests cannot find a cause that needs two changes.
- The no-speech threshold alone is harmful: 84 windows skipped and 66 of 145 short replies
  lost. With no logprob threshold there is no exception for confident text.

## BREAK

- Incident 06.1: thresholds copied without the tuple leaves `active_guards == {"skip"}`.
  Zero retries, WER 0.093. With the tuple: WER 0.066.
- 2.4 and 1.35 on token bytes give equal rows here, because no loop in these files fell in
  the band between them. Do not conclude that the unit does not matter; see the first table.
- Batched, one default back at a time:

| Batched variant | Silent insertions | Short replies lost |
|---|---|---|
| default (VAD on, no timestamps) | 7 | 31/145 |
| VAD off | 13 | 6/145 |
| timestamps on | 7 | 39/145 |
| both back | 100 | 9/145 |

The 13 is a blind spot. Without timestamps a segment covers its whole chunk, so it almost
always overlaps some speech and `silent_insertions` counts nothing. With timestamps the same
audio shows 100. "Short replies lost" is flattered in the same way: a reply counts as found
when its word appears anywhere in the chunk. Compare such rows only on WER, or add word times.

In this toy, VAD explains most of the lost short replies in batched mode. This follows from
the assumed VAD scores. It says nothing about issue #1179, whose cause the README records as
unresolved; only a replay on the real runtimes can test that.
