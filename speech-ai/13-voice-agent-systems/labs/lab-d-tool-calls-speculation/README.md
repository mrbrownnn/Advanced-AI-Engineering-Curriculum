# LAB D — Tool Calls Under Disfluency and Speculation

**Hardware**: CPU
**Effort**: 3.5h

Spec: [README §06 LAB D](../../README.md#06-engineering-labs) (Lessons 13.3 and 13.5).

## Situation

A booking agent starts its LLM as soon as the user seems to be done. Callers say things like
"to Rome — no, Milan", and some of them get a ticket to Rome. You will build the part that decides what may
happen before the turn is confirmed: the gate that holds speech, and the controller that lets a tool run.

Callers, detectors, LLM and tool are simulated from the assumed times in `starter/scripts.py`. The LLM
is perfect: it always takes the last city it heard. So every wrong booking here is a control error.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

1. `starter/gate.py`: the speculation gate. It must never play a withdrawn answer, never lose a
   confirmed one, and never get stuck.
2. `starter/controller.py`: the handlers that decide who may run a tool, under three policies.
3. `starter/ledger.py`: q, f, waste, the expected saving, and the two correctness measures.

Provided, read them: `scripts.py` (callers and times) and `sim.py` (the event simulator).

One term to keep apart: a **confirmed** turn is a turn that the endpointer closed after
800 ms of silence. The user may still come back.

## BREAK

1. "Rome — no, Milan" with a fast tool (200 ms) and the preemptive policy. Read the event log.
2. A correction during the tool call, with and without mute, for `effect_at` 0, 0.5 and 1.
3. A slow tool (1.2 s) and a tool that fails once. Why does the number of stale bookings go *down*?
4. In your gate, go to DROPPING on every cancel. Which later answer does the user never hear?

The planted bug of this module is in LAB C.

## Coverage of the spec

| §06 item | Here | Left for your own agent |
|---|---|---|
| Eager start, tool policy, mute, filler | experiment | the same switches in your framework |
| First response, answer, tool latency | simulated | one clock over real services |
| Stale bookings, pass@1, withdrawn audio | exact from the event log | arguments and side effects in a sandbox account |
| q, f, waste, saving | experiment | at least 50 logged turns |
| Self-correction, late correction, slow tool, tool error | scripted | 20 spoken utterances with your recognizer, which also makes errors |

## Run

```bash
cd 13-voice-agent-systems/labs/lab-d-tool-calls-speculation
python -m pytest tests -q
python experiments/run_policies.py        # writes results/<stamp>-policies/
```

## Submit

`report.md`, your `starter/`, and the `results/` directory you cite.
