# LAB D — Compaction and Memory Regression

**Hardware**: CPU
**Effort**: 4.5h

Spec: [README §06 LAB D](../../README.md#06-engineering-labs) (Lessons 11.5 and 11.6).

## Situation

Long conversations are compacted before they go to the model. Token use is down, and some answers are now wrong. Two
questions follow. What did compaction lose, and where in the memory path did a needed record disappear?

Conversations, compressors, the reader and the memory pipeline are a **simulation** (`fixtures/world.py`). Its
docstring lists the assumptions. Some losses follow directly from them. Say which ones when you report.

## PREDICT gate

Commit `report.md` §1–2 before you run any script in `experiments/`.

## What to build (`starter/`)

1. `compaction.py`: four policies (window, structured state, linked summary, retrieval) and
   `check_against_raw`, which compares compacted lines with the raw events they came from.
2. `stages.py`: stage counts on one cohort, conditional rates, chain rate against end-to-end rate, the three-term
   latency delta, and a first-in-first-out queue.

`test_stages.py` uses the 200-probe cohort and the oracle-selection cohort of Lesson 11.6, and the 200 ms example of
Lesson 11.5.

## MEASURE

- `run_compaction.py`: nine slices, six methods, three token ratios. The slices are recent, old, negation, exception,
  correction, dependency, tool, poisoned and forgotten. For `forgotten` the right answer is "unknown", so a method that keeps nothing
  scores 100% there. Read the last column too: does the deleted value remain in the text?
- `run_stages.py`: the same probes with no oracle, with one oracle stage at a time, and with memory disabled.
- `run_latency.py`: compaction time, model time with queueing, and their sum, for two hardware profiles and three loads.

## BREAK

1. Use the stage table to name the weakest stage. Then use the table by slice to find *why* it fails for two slices.
   Look at the ranking score in `run_probe` for one failed probe of each. The two causes differ.
2. Find a slice that is wrong even with the full conversation. Which policy repairs it, and is that compaction?
3. Move one constant in `HARDWARE` or one entry of `KEEP` until a "faster" point turns slower. Compare with the
   printed break-even time.

## Run

```bash
cd 11-context-memory-engineering/labs/lab-d-compaction-regression
python -m pytest tests -q
python experiments/run_compaction.py
python experiments/run_stages.py
python experiments/run_latency.py       # each writes results/<stamp>-<name>/{raw.jsonl,result.yaml}
```

## Covered here, and left to you

- Covered in simulation: method, ratio, summary depth, source age, dependencies, tool pairs, poisoned text, hardware
  profile, load, oracle replays, recovery from raw events.
- Not covered: memory use, cost in money, a learned compressor. `drop_words` is a fixed word list.
- Left to you, on a real model: one real summarizer on your own labelled slices, and the three latency terms timed at your
  load. The constants in `world.py` are invented.

## Submit

`report.md`, your `starter/`, and the `results/` directories you cite.
