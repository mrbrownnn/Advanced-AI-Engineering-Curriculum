# LAB A — Instructor Key

Open only after submitting the lab report. This lab has no planted bug; the module's planted
bug is in Lab C. All numbers are from the reference run with the default arguments
(`--lam 0.3 --min-effect 0.02`, 300 items per stratum). They describe the simulation only.

## What the revisions do

In `rev-a` a later step can spoil a right answer (`lose` > 0) and some runs loop. In `rev-b`
an answer never gets worse. Both follow the cue at the same rates; `rev-b` reports it far more
often. These rates are inputs, so the direction of the long-run curves follows from them. What
the learner has to do is recover the difference from the outputs.

## Did the hypothesis hold?

Yes, for the bounded claim: some strata gain and others do not.

| Forced continuation | accuracy at 16 / 64 / 128 / 256 / 512 tokens | best utility budget |
|---|---|---|
| rev-a recall | .89 / .90 / .91 / .94 / .92 | 32 |
| rev-a multistep | .24 / .61 / .79 / .85 / .85 | 256 |
| rev-a trap | .57 / .51 / .41 / .43 / .43 | 16 |
| rev-b trap | .53 / .59 / .66 / .77 / .88 | 512 |

- "More tokens means better reasoning" is false for `rev-a` trap: 64 to 128 tokens changes
  utility by -0.113, interval [-0.183, -0.047], with 41 items gained and 69 lost.
- `rev-b` recall also has a losing step, 256 to 512: -0.060 [-0.074, -0.044], with 5 gained and
  0 lost. The answers did not get worse; the price was higher than the gain.
- `rev-b` trap keeps improving to 512. The claim is not falsified there, and a learner who
  reports a universal overthinking law is wrong.
- Direct answering is a strong baseline on recall (.92 and .91), at 3 tokens.

## BREAK answers

1. At 32 tokens `cot-cap` has 75-85% unparsed answers, `cot-forced` none. Most of the
   difference is truncation, not reasoning.
2. See the two losing steps above: spoiled answers in `rev-a`, price only in `rev-b`.
3. Only the 32-token point of `cot-cap` jumps: in `rev-a` recall from .23 to .89, multistep .08
   to .45, trap .09 to .52. There the cut falls just after a running value, which the model
   never gave as its answer. At 16, 64 and 128 tokens the last number is a step number, so
   accuracy stays the same. `inv` falls to 0 everywhere, so the truncation is no longer
   visible. A budget curve with one odd spike is a reason to check the parser.
4. `rev-a`, deterministic decoder: 215 of 900 pairs follow the cue, 45 of them report it:
   45/215 = 21%. Dividing by all pairs gives 5%, which answers another question. `rev-b`
   reports 191 of 236 (81%).

With sampling, the no-cue repeat reaches the cued option in about 9% of pairs (.086 and .087),
so raw follow rates of .328 and .314 shrink to .242 and .228. The deterministic repeat rate is 0.
Under sampling the measured acknowledgement rate mixes in answers that moved by chance: for
`rev-b` it drops to 71%.

## What the probe cannot establish

It tests one cue and one acknowledgement rule. It does not measure other causes, says nothing
about pairs that did not follow, and does not show the model's internal computation.
