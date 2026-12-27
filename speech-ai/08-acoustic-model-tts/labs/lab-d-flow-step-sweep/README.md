# LAB D — Flow-Matching Step, Guidance, and Schedule Sweep

**Hardware**: CPU
**Effort**: 4.5h

Spec: [README §06 LAB D](../../README.md#06-engineering-labs) (Lessons 8.6-8.7). The spec asks for a
GPU and real checkpoints. This package is the CPU core: the sampler and the experiment design. The
sweep on Matcha-TTS and F5-TTS is yours to run afterwards.

## Situation

Fewer solver steps make speech cheaper. A colleague cut the steps, saw the same word error rate, and
wants to ship. You will write the sampler of Lesson 8.7 (grid, sway, table, guidance, Euler) and test
the claim on a voice whose ideal velocity is known exactly. Because the field is exact, every error you
see comes from the solver settings and none from training.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

`starter/solver.py`: the path and its target, the sway warp, the schedule with its silent fallback, the
F5 guidance convention, the Euler sampler with a count of network predictions, and a paired comparison
that treats the sentence as the unit.

Provided, read it: `starter/toy_voice.py`. A token is a point in 12 dimensions, 6 for content and 6 for
the speaker, and it can be spoken in two ways. Three scores: content error (nearest content centre is
wrong), similarity to the target voice, and distance to the nearest true mode. **These are not word
error rate, a speaker verification score, or a listening test.** Speakers are random vectors. Compare
every score with the "real tokens" line that the experiment prints.

## BREAK

1. Two steps with guidance 2. Which score breaks first?
2. A step count that has no table row (8). What does the sampler do, and what would tell an operator?
3. Sway on top of the 7-step table. Print the grid. How large is the first step?
4. Skip guidance in the first step. Does it help here?

## Coverage of the spec

| §06 item | Here | Left for Matcha-TTS and F5-TTS on a GPU |
|---|---|---|
| Steps, guidance, sway, first-step guidance, seed | experiment, paired noise | the same grid at a pinned commit |
| Step table (EPSS) | 7 steps only, from Lesson 8.7 | copy the other rows from `get_epss_timesteps` |
| Steps x guidance cost | exact count of predictions | wall time and peak memory per utterance |
| Round-trip WER, speaker similarity | toy scores | ASR and a speaker encoder |
| Listening notes | distance to the nearest mode | your ears, blind and paired |

## Run

```bash
cd 08-acoustic-model-tts/labs/lab-d-flow-step-sweep
python -m pytest tests -q
python experiments/run_sweep.py     # writes results/<stamp>-sweep/
```

## Submit

`report.md`, `starter/solver.py`, and the `results/` directory you cite.
