# LAB D — Instructor / BREAK Key

Open only after submitting the lab report. All numbers: toy model `base`, synthetic scenes, reference implementation.

## Planted bug

`starter/bugged_vcd.py`, last line of the loop: `inputs_cd = next_inputs(inputs_cd, step)`. The contrastive branch
continues from the cache of the *clean* step. It must be `step_cd`. From the second token on, both branches read the clean
image, their logits are equal, and (1 + alpha) l - alpha l = l. VCD turns into "constraint only".

This has the same effect as the state-copy bug of VCD's first release (Lesson 10.6, issue #13): the first token is right, so one-word POPE
answers do not show it. In that release the cause was a copy inside the loop; here it is one wrong name.

How to find it:

- In the caption table, with the bug, "greedy, VCD" at step 500 and at step 999 are *identical* to greedy (CHAIR_s 0.340), and "sample, VCD"
  is identical to "sample, constraint only" (0.423). Two noise levels that give the same captions are the first suspicion.
- The step table shows a difference of 1.7 (step 500) or 3.2 (step 999) at the first token and exactly 0.0 afterwards. Repaired, it stays
  between about 0.7 and 7 at every step.

| 300 captions | CHAIR_s, bug | CHAIR_s, repaired | mentions | object recall |
|---|---|---|---|---|
| greedy | 0.340 | 0.340 | 5.72 | 0.819 |
| greedy, VCD step 500 | 0.340 | 0.257 | 5.40 | 0.770 |
| greedy, VCD step 999 | 0.340 | 0.170 | 5.39 | 0.756 |
| sample | 0.583 | 0.583 | 5.80 | 0.738 |
| sample, constraint only | 0.423 | 0.423 | 5.81 | 0.786 |
| sample, VCD step 500 | 0.423 | 0.327 | 5.44 | 0.760 |
| sample, VCD step 999 | 0.423 | 0.247 | 5.38 | 0.746 |

With the bug present, the author can still claim "VCD lowers CHAIR_s from 0.583 to 0.423 against sampling". The number is real; the contrast had no part in it.
Mentions and recall in the table are from the repaired loop.

## POPE (`run_pope_controls.py`, alpha 1, beta 0.1)

| Split | Method | Acc | Y | matched-bias Acc | method minus matched, 95% interval |
|---|---|---|---|---|---|
| random | greedy | 0.913 | 0.475 | | |
| random | VCD 500 | 0.902 | 0.471 | 0.914 | -0.012 [-0.019, -0.006] |
| random | VCD 999 | 0.908 | 0.472 | 0.913 | -0.005 [-0.012, 0.002] |
| popular | greedy | 0.915 | 0.473 | | |
| popular | VCD 500 | 0.911 | 0.466 | 0.913 | -0.001 [-0.007, 0.004] |
| popular | VCD 999 | 0.913 | 0.468 | 0.915 | -0.001 [-0.008, 0.006] |
| adversarial | greedy | 0.836 | 0.552 | | |
| adversarial | VCD 500 | 0.842 | 0.536 | 0.844 | -0.002 [-0.011, 0.007] |
| adversarial | VCD 999 | 0.827 | 0.554 | 0.836 | -0.009 [-0.018, 0.001] |

| Split | sample | constraint only | VCD 500 | VCD 999 | share of the VCD gain, 500 / 999 |
|---|---|---|---|---|---|
| random | 0.863 | 0.879 | 0.883 | 0.891 | 0.80 / 0.57 |
| popular | 0.870 | 0.886 | 0.893 | 0.902 | 0.71 / 0.50 |
| adversarial | 0.777 | 0.784 | 0.805 | 0.805 | 0.26 / 0.27 |

**Hypothesis, first part: held in five of six cells.** VCD's greedy accuracy is inside the uncertainty of the matched bias, except random at
step 500, where it is *worse* than the control. It never beats the control. Note what an interval that contains 0 allows: gains up to about 0.007 are not excluded.

**Second part: held on random and popular (50% to 80%), not on adversarial (about a quarter).** There, the contrast adds something that truncation does not.

More answers:

- **All sampled methods lose to plain greedy** (0.913 / 0.915 / 0.836). A gain against a sampling baseline is mostly a gain towards greedy.
- **Recall goes down here (0.888 to 0.881), while the paper's table shows recall going up.** The yes-ratio hardly moves. The toy's noisy branch says "yes" about as often as "no",
  so subtracting it has no fixed direction. The direction depends on what the model believes when it sees noise. Do not transfer it.
- **a/k leaves the range 0 to 1** (1.769 on random, -1.429 on adversarial). VCD moves answers both ways: 47 to yes and 60 to no on random at step 500. The identity needs
  one direction. The flip table is the instrument: 16 of the 47 and 21 of the 60 new answers were right.
- **The yes-push rule equals its matched bias exactly.** For two answers it is a threshold on the margin. It loses 0.022 on random and 0.112 on adversarial, where
  the model already leans to yes. In the critique's tables yes-push helps a no-leaning model; this toy's threshold is already near its best on random.
- **Fallback alpha 0.5** gives smaller changes of the same kind (random, step 500: 0.908 against 0.902). Reporting it as "VCD, alpha 1" would hide the setting.

## Captions, repaired loop

CHAIR_s change at matched mentions: greedy step 500 -0.083 [-0.127, -0.040], step 999 -0.170 [-0.220, -0.127]; sampling, constraint only
-0.163 [-0.207, -0.123], VCD 999 -0.330 [-0.387, -0.277]. So on long outputs VCD does more than its controls in this toy, although POPE shows nothing.
That is the reason why Lesson 10.7 asks for both. The gain has a price: object recall falls from 0.819 to 0.756 with nearly the same number
of correct mentions, so more mentions are repeats. Two prefills instead of one and about twice the time per caption.
No sampling control is matched on recall here; a stricter constraint might buy the same trade. That is a good extension.

## Mutations tried

Schedule shifted by one step, signal scaled by abar, cutoff in the wrong space, cutoff over the batch, cutoff from the contrasted logits, contrast with the wrong sign,
yes-push without the absolute gap, without the mass test, or writing into its input, bias on a margin instead of between two, wrong "right" count,
unsigned a/k; in the loop: shared state, both branches on the same image, wrong trace. Each fails a test. The first flip test missed one of these, and its data were changed.
