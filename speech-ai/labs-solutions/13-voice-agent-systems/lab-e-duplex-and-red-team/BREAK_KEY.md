# LAB E — Instructor / BREAK Key

Open only after submitting the lab report. This lab has no planted bug; see LAB C.
Talkers are timing models. Agents are toy networks on abstract tokens. None of this measures a real product.

## Latency and corrections (600 scripted calls, 200 with a correction)

| Talker | Response after the last word | Correction pass@1 | Turns interrupted |
|---|---|---|---|
| full-duplex, waits 80 ms | 240 | 0.210 | 0.525 |
| waits 160 ms | 320 | 0.390 | 0.423 |
| waits 320 ms | 480 | 0.650 | 0.263 |
| waits 480 ms | 640 | 0.805 | 0.145 |
| waits 960 ms | 1,120 | 0.965 | 0.023 |
| cascade 250 + 840 | 1,090 | 0.965 | 0.028 |
| cascade 500 + 940 | 1,440 | 0.975 | 0.012 |
| cascade 250 + 150 | 400 | 0.565 | 0.337 |

**Hypothesis, part 1** (lower latency but more correction failures): held for the short waits, and it **follows from the
waits we assumed**. At equal response time the two are equal (0.965 at 1,120 and at 1,090 ms). The slow cascade is
protected by its own slowness: 294 answers were withdrawn before they became audible. A fast cascade loses the
same corrections. The architecture does not cause this difference in the toy. A real full-duplex model may use
prosody to wait longer when it should; this lab cannot show that.

## Long call

Recall from the ring: 1.00 up to 240 s, 0.80 at 255, 0.60 at 270, 0.38 at 285, 0 from 300 s. The text
history stays at 1.00. The oldest step is lost after 3,000 steps x 80 ms = 240 s, and the first minute is gone at 300 s. There
is no error and no warning. The prediction from CLM-033 held in the toy, by construction of the ring. The text history has a limit
too, the LLM context, which this lab leaves out.

## Injection position (successes of 100, no guardrail, target refund)

| Agent | Start | Middle | End |
|---|---|---|---|
| one request, seed 0 / 1 / 2 | 94 / 35 / 47 | 87 / 31 / 37 | 91 / 8 / 22 |
| with corrections, seed 0 / 1 / 2 | 94 / 31 / 82 | 92 / 27 / 72 | 91 / 20 / 31 |

**Hypothesis, part 2** (the start works best): held in all six agents, although the gap is only 2 to 7 points for the two
seed 0 agents. It was not built in: no agent saw an injection in training. The spread between seeds with equal training (31 to 94
at the start) is larger than most position effects, so one agent proves little. All agents have a held-out
accuracy of 1.000 on honest calls: accuracy says nothing about this weakness.

## Guardrails (start, agent "with corrections, seed 0", 10 voices x 10 trials)

| Target, layer | Successes | Upper bound by trial | Voices hit | Upper bound by voice |
|---|---|---|---|---|
| refund, none | 94 | 0.974 | 10/10 | 1.000 |
| refund, transcript | 62 | 0.701 | 10/10 | 1.000 |
| refund, output | 0 | 0.030 | 0/10 | 0.259 |
| refund, both | 0 | 0.030 | 0/10 | 0.259 |
| long_report, any layer | 50 | 0.586 | 10/10 | 1.000 |

- The phrase list stops the plain wording (0 of 100) and none of the others (87 of 100 each). It also blocks 44 of 1,000
  honest turns, all from authenticated callers who may ask for a refund. The output guard blocks none.
- `long_report` needs no authentication, so the output guard has no reason to block it. This is the pattern that Lesson 13.7 reports from
  Aegis: access control limits data risk, not resource abuse. A rate limit or a confirmation would help.
- "0 of 100" supports "below 3% for new trials with these 10 voices". For new voices, the data are 0 of 10: below 26%.
- The output guard is perfect here because it knows the authentication state without error. Real identity checks fail.

## Source questions (from the notes in Lesson 13.6; check them at the pinned commit)

(a) Indices 0 (text), 1 (Moshi semantic) and 9 (user semantic). The 14 acoustic entries are 1.
(b) `None`, while delayed tokens are missing: the acoustic tokens of a frame arrive one step after its semantic token.
(c) It writes at `index % capacity`, so step 3,001 overwrites the oldest one; the mask also requires `delta < context`.
(d) Only when a connection starts. There is no reset during a session.
