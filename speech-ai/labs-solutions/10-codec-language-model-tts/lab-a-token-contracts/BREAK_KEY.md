# LAB A — Instructor / BREAK Key

Open only after submitting the lab report. This lab has no planted bug; the module's
planted bug is in LAB B.

## Counts (exact)

10 s target, 3 s prompt, no text tokens:

| Contract | AR steps | NAR passes | Last context | bit/s |
|---|---|---|---|---|
| valle_g1 | 751 | 7 | 975 | 6000 |
| valle_g2 | 376 | 7 | 488 | 6000 |
| valle_g4 | 189 | 7 | 245 | 6000 |
| cosyvoice2 | 251 | 0 | 325 | 317.0 |
| tadicodec | 64 | 0 | 82 | 87.5 |
| vibevoice | 76 | 0 | 98 | continuous |

Grouping leaves the bit rate unchanged: the same tokens are produced in fewer steps.
With grouping, the prompt is also seen as groups (225 frames become 57 positions at G = 4).

Common errors: `math.ceil(0.28 * 25)` is 8, not 7, in floating point; prompt frames counted
instead of prompt groups; the EOS step forgotten.

## Times (three runs of the reference on a shared, loaded laptop CPU)

| Error against measured time | small | large | small + diffusion head |
|---|---|---|---|
| own linear fit, range over 3 runs | -18% .. +10% | -32% .. +13% | -20% .. +7% |
| workloads within ±25% (16 each run) | 16, 16, 16 | 16, 16, 10 | 16, 16, 16 |
| own constant ms/step, within ±25% | 11, 10, 11 | 10, 14, 9 | 16, 15, 14 |
| cost borrowed from "small", median | (own model) | -69%, -67%, -67% | -72%, -63%, -67% |

**Hypothesis:** the "within ±25% for a fixed model" part held for two toy models in every
run. For "large" it held in two runs and failed in the third (10 of 16), where the probe
blocks of that model disagreed by 1.35x. So the noise of the machine was as large as the
tolerance. The "not across models" part held in every run: step counts are equal, times
differ by about a factor of three.

The diffusion-head model has the same steps and the same context term as "small". Its fixed
part per step is about three to four times larger. A report that lists AR steps only would
call the two models equal.

The constant ms/step rule is calibrated at a short context, so it mostly predicts too little
time, and it is worst for long prompts and long targets at 75 Hz. It does better with a
diffusion head, because the fixed part dominates there.

## What an earlier design got wrong

The first version of the experiment probed each model once and then ran all workloads. On a
loaded machine almost every prediction was too low, by up to 67%, and the hypothesis looked
false. Probes and long runs of the same length agreed when they were taken close together in
time. The error was drift in machine load, not a missing term in the cost model. Probe
blocks are now spread between the workloads. A learner who moves them back (BREAK 2) should
be able to reproduce this under load.

Exact figures differ between machines. Grade the reasoning and the drift check.
