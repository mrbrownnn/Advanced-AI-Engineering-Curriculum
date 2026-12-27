# LAB D — Pinned Pipeline Trace and the Scoring Matrix

**Hardware**: CPU
**Effort**: 4h

Spec: [README §06 LAB D](../../README.md#06-engineering-labs) (Lessons 7.6 and 7.7, Incident 07.1).

## Situation

A release changed the diarization library and the scoring script on the same day. DER moved.
Nobody can say whether the system changed, the ruler changed, or both. You will build an exact
scorer whose conventions are visible, trace a pipeline stage by stage, swap one component at a
time, and then audit a colleague's scorer for long recordings.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

1. `starter/scoring.py`: collar zones under two semantics, the scored timeline, the optimal label
   mapping, DER with its components, and JER. Times are exact. There is no frame grid.
2. `starter/pipeline.py`: the chunk grid, overlap-add, the speaker count, and the reconstruction.

Provided, read it: `../_shared/pipekit.py` runs a simulated hybrid pipeline and calls a hook after
every stage. It holds two settings, V1 and V2, and `swap()`, which moves one component across.

**The pipeline is a simulation and the version settings are invented.** V2 is *assumed* to segment
and embed better than V1. So "V2 is better" is an input, not a finding. What you can learn is how
the scoring convention and the single swaps change the picture. The stage times are those of the
simulator.

## Experiment

`run_scoring_matrix.py` prints the stage shapes, the four-setting matrix for five systems (V1, V2,
and V1 with one V2 component), JER and the loss of the quietest speaker, all pairwise DER
differences, the collar equivalence, and the block scorer's numbers.

## BREAK

1. Planted bug: `starter/bugged_long_file.py` scores long recordings in blocks. It runs, and it
   agrees with your scorer on several of the five systems. Finish `scoring.py` first. Then find out
   when the two disagree, in which component, and why. Fix the file in place.
   `tests/test_break.py` stays red until you do.
2. Swap one component at a time. One swap is much worse than either full version. Explain it from
   Lesson 7.4 before you read the settings.
3. Collar equivalence: pyannote 0.5 against md-eval 0.25. Then compare the *same printed number*
   under both semantics.

## Coverage of the spec

| §06 item | Here | Left for the real pipeline |
|---|---|---|
| Two pinned versions | simulated settings | pyannote-audio 3.1.1 and the pinned develop commit, each with its checkpoint revision |
| Stage trace with hooks | shapes from the simulator | shapes and times from the real hooks |
| Step, clustering, checkpoint | `Version` fields; change `step` yourself | the pinned constructor defaults |
| Four settings, DER parts, JER, boundary count | exact | the same outputs through pyannote.metrics and `md-eval.pl` |
| Collar equivalence | both semantics in your scorer | the two real scorers on one RTTM pair; they must agree to rounding |

Your scorer computes the label mapping on the scored region. Check whether the real scorers do the
same when a collar is set, because that alone can make two of them differ.

## Run

```bash
cd 07-vad-diarization/labs/lab-d-pipeline-scoring-matrix
python -m pytest tests -q
python experiments/run_scoring_matrix.py   # about 8 s
```

Needs `torch` (CPU), because the shared speaker module imports it.

## Submit

`report.md`, your `starter/` with the repaired scorer, and the `results/` directory you cite.
