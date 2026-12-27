# LAB D — Instructor / BREAK Key

Open only after submitting the lab report. Numbers are from the reference run on synthetic clips.

## Planted bug

`starter/bugged_ingest.py` converts each 1 s block on its own. The filter needs samples on both
sides of every output sample. At a block edge it sees zeros instead of the neighbouring audio, so
the level dips there on both sides of the edge. The block holds a whole number of conversion periods, so length and
timing stay exact.

One 3.6 s test file, service against whole-file conversion:

| Source rate | Largest difference | Where | Samples off by more than 1e-3 |
|---|---|---|---|
| 44.1 kHz | 0.0085 | 32,000 (the 2 s edge) | 9 of 57,561, all at 16,000 and 32,000 +- a few |
| 48 kHz | 0.0086 | 32,000 | 9 |
| 22.05 kHz | 0.0066 | 32,000 | 9 |
| 8 kHz | 0.0021 | 15,999 | 1 |

At the three higher rates no guard rule fires, with or without the hole rule. At 8 kHz the bandwidth
rule fires, because the file really is narrowband. A few clicks per file do not move
statistics over whole files. The shortest route is a replay and a look at the index of the
largest difference: multiples of the block length. The size depends on how loud the audio is at the edge.

Fix: give each block context from its neighbours (more than half the filter length, in whole
periods) and cut the matching output samples off. Converting the whole file is also correct but
loses the bounded memory, and a test rejects it.

## Hypothesis 1: every fault caught, no false alarms. Fails for the codec.

100 clips per row. Clips that break each rule:

| Fault | duration | peak | clipping | level | bandwidth | any §06 rule | holes |
|---|---|---|---|---|---|---|---|
| clean | 0 | 0 | 0 | 0 | 0 | **0** | 0 |
| wrong declared rate | 100 | 0 | 0 | 0 | 100 | 100 | 100 |
| missing /32768 | 0 | 100 | 100 | 100 | 0 | 100 | 0 |
| interleaved stereo | 100 | 0 | 0 | 0 | 0 | 100 | 0 |
| antiphase downmix | 0 | 0 | 0 | 100 | 0 | 100 | 0 |
| 8 kHz upsampled | 0 | 0 | 0 | 0 | 100 | 100 | 100 |
| lossy round trip | 0 | 0 | 0 | 0 | 0 | **0** | 100 |
| +12 dB and clipping | 0 | 0 | 43 | 100 | 0 | 100 | 0 |

- The §06 statistics miss the toy codec completely. It keeps duration, level, peak, and some power in
  every band. The hole rule finds it, by construction: the toy empties bins.
- The hole rule is fragile. On clean clips without microphone noise it fires on 100 of 100. It also
  fires on 5 and 22 of 100 clean files that went through converter 1.0 and 1.1. It should mark files for review, not reject them.
- Clipping alone finds 43 of 100 of the +12 dB clips. The level rule finds the rest, and only because
  the clean level range is narrow (6 dB) and known.
- 0 of 100 false alarms bounds the rate at about 3% (95%, rule of three), for clips like these.

## Hypothesis 2: bandwidth. Held on the toy recogniser, partly by design.

SER change against native audio, 60 clips, paired bootstrap intervals:

| Condition | Absolute features (native 0.125) | Mean-normalized (native 0.085) |
|---|---|---|
| 8 kHz upsampled | +0.268 [0.232, 0.303] | +0.647 [0.613, 0.685] |
| native, low-pass 4 kHz | +0.257 [0.214, 0.299] | +0.608 [0.561, 0.660] |
| low-pass 4 kHz + full-band noise | +0.368 [0.332, 0.403] | +0.475 [0.439, 0.508] |
| lossy round trip | +0.079 [0.029, 0.124] | +0.271 [0.214, 0.324] |
| missing /32768 | +0.497 [0.454, 0.536] | 0.000 |
| +12 dB and clipping | +0.042 [0.011, 0.072] | 0.000 [-0.004, 0.004] |
| wrong declared rate | +1.736 | +0.703 |
| interleaved stereo | +0.693 | +0.703 |
| antiphase downmix | +0.875 | +0.836 |

- The low-pass reproduces 96% and 94% of the gap. Three of the seven sounds have energy above
  4 kHz by design, so the direction is built in. The size is not a prediction for a real model.
- Filling the empty band with weak noise changes the result in both directions. So part
  of the cost is the unusual empty band itself, not only lost information.
- The codec costs errors and passes the §06 rules. A missing /32768 breaks three rules and costs the
  mean-normalized recogniser nothing. Detection and cost are different questions.
- SER can exceed 1 because insertions count. The wrong-rate array is 2.76 times too long.

## Break answers

- Mixed corpus, 400 clips, 17 truly narrowband: the header rate finds 1, measured bandwidth finds 17,
  with no false alarm. The 5% hidden share is an assumption.
- Version 1.0 against 1.1: no §06 rule fires. A replay shows that all 100 files differ, by 0.002 to
  0.025. The SER changes against native are small (-0.017 and -0.015; +0.003 and +0.018). Record the library version;
  statistics will not reveal it.
- Incident replay: the first divergence is "channels". The one-stage swaps show that the resampler and the
  level step also differ. The first divergence hides later ones, so swap one stage at a time.
