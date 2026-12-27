# LAB D — Instructor / BREAK Key

Open only after submitting the lab report. Toy embedders, simulated transcripts and
simulated times. None of these numbers describes a real TTS, ASR or speaker model.

## Planted bug

`starter/bugged_loadtest.py` computes `took = free - start`: the time from the start of the
batch to its end. The client waits from its arrival, so the time in the queue and in the open
batch window is missing. Timeouts are derived from the same number and vanish too.
Fix: `took = free - arrivals[k]`.

Shortest route: at batch 1, p50 is 0.35 s at every load, also when requests arrive about
twice as fast as they can be served. Or compare `latency_s` with
`finish_s - arrival_s`, which are both in the record.

| 3,000 requests | Bugged p50 / p99 / timeouts | Fixed p50 / p99 / timeouts |
|---|---|---|
| 0.5/s, batch 1 | 0.35 / 0.41 / 0 | 0.36 / 0.84 / 0 |
| 2.7/s, batch 1 | 0.35 / 0.41 / 0 | 2.59 / timeout / 90 |
| 6.0/s, batch 1 | 0.35 / 0.41 / 0 | timeout / timeout / 2941 |
| 6.0/s, batch 32, no window | 0.75 / 1.44 / 0 | 1.10 / 2.33 / 0 |
| 6.0/s, batch 32, 2 s window | 1.64 / 2.50 / 0 | 2.78 / 4.14 / 0 |

The bug reverses a decision: at 6 requests per second it makes batch 1 look fastest, while in
truth 98% of its requests time out. RTFx is not affected, because it uses the busy time.

## Speed (fixed)

| Load | Config | RTFx | Busy | p50 / p95 / p99 (s) |
|---|---|---|---|---|
| 0.5/s | batch 1 | 14.4 | 18% | 0.36 / 0.65 / 0.84 |
| 0.5/s | batch 32, no window | 14.5 | 18% | 0.36 / 0.63 / 0.74 |
| 0.5/s | batch 32, 2 s window | 22.3 | 11% | 2.33 / 2.63 / 2.76 |
| 6.0/s | batch 1 | 14.4 | 100% | timeouts |
| 6.0/s | batch 32, no window | 30.9 | 99% | 1.10 / 1.99 / 2.33 |
| 6.0/s | batch 32, 2 s window | 42.1 | 72% | 2.78 / 3.84 / 4.14 |

- The best RTFx never has the best latency here. The window buys throughput with waiting time.
- "Batch 32" without a window is batch 1 at low load: the mean batch is 1.0. RTFx is a property
  of the load as well as of the configuration.
- The cost model decides the sizes. That a fixed cost per batch rewards batching is an assumption.

## Hypothesis: depends on what counts as a changed ranking

The spec rejects it "if no ranking changes across all four instrument swaps".

| Prompt noise | SIM (Q - P): clean, raw / resynth.; robust, raw / resynth. | WER P, Q: strong / weak (numbers cleanup) | Reversals: bare means / intervals |
|---|---|---|---|
| 0 | +0.127 / +0.123; +0.147 / +0.147 | 0.026, 0.016 / 0.080, 0.057 | 0 / 0 |
| 0.1 | +0.777 / +0.550; +0.155 / +0.062 | 0.026, 0.018 / 0.080, 0.074 | 0 / 0 |
| 0.3 | +0.916 / +0.675; +0.143 / +0.015 (tie) | 0.026, 0.021 / 0.080, 0.116 | 2 / 0 |

- **By bare means it held at noise 0.3 only**: the swap strong to weak reverses the WER ranking
  under both cleanups. SIM never reverses.
- **With intervals it was rejected at every noise level.** P against Q is a tie under the strong
  ASR model and a clear win for P under the weak one. A tie is not a reversal.
- The size of the SIM gap still depends heavily on the instrument: 0.92 under the clean
  embedder and 0.14 under the robust one, on the same audio. The clean embedder rewards Q for
  copying the noise, because noise is not something it learned to ignore.
- At noise 0.3 two metrics disagree: SIM prefers Q (tie in one of four cells), and WER under the
  weak ASR model prefers P. No single number decides the release.

## Other observations

- Resynthesized prompt: the ceiling for the same natural voice falls from 0.874 to 0.290 (clean
  embedder, noise 0). SIM against a raw prompt and SIM against a resynthesized prompt
  cannot be compared. Always report the ceiling.
- In several cells Q reaches or exceeds the ceiling (0.297 against 0.290). The ceiling is itself a
  mean over 80 voices with other vowel content, not a hard limit.
- Cleanup: the strong ASR model writes digits. `seed_cleanup` adds about 0.037 to the WER of
  both systems and leaves the verdict unchanged. The weak model writes words, so its WER does
  not change. The distance between the two ASR models does: on P, the strong model's lead is
  0.054 after `number_cleanup` and only 0.017 after `seed_cleanup`.
- A 30-turn session meets at least one p99 turn with probability 0.260, if turns are independent.
