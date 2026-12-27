# LAB B — Aggregation Rules and Paired Intervals

**Hardware**: CPU
**Effort**: 4h

Spec: [README §06 LAB B](../../README.md#06-engineering-labs) (Lesson 12.3).

## Situation

You have the raw error counts of two ASR systems on the same utterances. A release meeting
wants one number and a yes or no. Five tools in your company average in five different ways,
and the nightly report has an interval that nobody has checked. You will compute all rules
from the same counts, and then test the intervals against a population with a known WER.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

1. `starter/aggregate.py`: pooled, utterance mean, filtered mean, group mean (speakers or
   datasets), and the share of errors that belongs to the worst group.
2. `starter/bootstrap.py`: resampling weights, percentile intervals, and the interval of a
   difference between two systems.

A resample is stored as integer weights: how often each utterance was drawn. If two systems
get the same weights, the comparison is paired. That is the whole trick.

Provided, read it: `population.py` simulates speakers of different difficulty and draws error
counts. **There is no audio and no ASR here.** The gain is that the true WER is known, so you
can count how often an interval contains it.

## BREAK

1. `run_rules.py` adds one speaker with a broken microphone. Look at each rule and interval.
2. `run_rules.py` and `run_intervals.py` also resample the two systems independently.
   Compare that with the paired result.
3. Planted bug: `starter/bugged_cluster.py` is the speaker bootstrap of the nightly report. It
   runs, it is seeded, and its intervals look reasonable. They are wrong. Do not start by
   reading the code: record what each replicate used and compare it with a case that you can
   work out by hand. Fix it in place. `tests/test_break.py` stays red until you do.

## Coverage of the spec

| §06 item | Here | Left for real transcripts |
|---|---|---|
| Pooled, utterance mean, filtered mean, speaker mean, dataset average | exact | feed in the counts of your Lab A harness |
| Utterance, speaker and paired intervals | exact method, simulated counts | your labelled set with speaker ids |
| Replicate count and seed | arguments of `weights`; vary them yourself | |
| Slices | three simulated datasets | noise, accent, device, language |
| One dominant speaker | experiment | find the top speaker in your own set |

## Run

```bash
cd 12-speech-evaluation/labs/lab-b-aggregation-intervals
python -m pytest tests -q
python experiments/run_rules.py        # writes results/<stamp>-rules/
python experiments/run_intervals.py    # writes results/<stamp>-intervals/
```

## Submit

`report.md`, your `starter/` with the repaired bootstrap, and the `results/` directories you cite.
