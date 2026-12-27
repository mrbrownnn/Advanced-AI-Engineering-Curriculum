# LAB A — Instrumented Cascaded Voice Loop

**Hardware**: CPU
**Effort**: 3h

Spec: [README §06 LAB A](../../README.md#06-engineering-labs) (Lessons 13.1 and 13.2).

## Situation

Your voice agent feels slow. Every team says that its own stage is fast. You will build the
loop that connects the stages, stamp every event on one clock, and show where the time goes.

The loop is real `asyncio` code. The microphone audio is synthetic, and the ASR, LLM and TTS
endpoints are fakes with assumed latencies. The clock is virtual: `starter/vclock.py` jumps to
the next timer, so a long conversation runs in milliseconds and always gives the same result.
**Every latency you measure here is simulated.** It is a result about the assumptions in
`services.Profile`, not about a product.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

1. `starter/loop.py`: the silence endpointer, the chunker that decides when text can go to TTS,
   and `run_turn`, which connects everything and records nine events.
2. `starter/waterfall.py`: stage durations, percentiles, the summary, and a ranking of proposals.

Provided, read them first: `vclock.py` (the clock) and `services.py` (callers, audio, VAD,
endpoints). Two details matter:

- `services.mic` gives the time at which a window ended on the *device*. The server sees the
  window one network delay later. The user's wait starts at the device time.
- A chunk is released only when the token after the boundary arrives. This lookahead is why 8
  tokens at 40 tokens/s take 200 ms after the first token, as in Lesson 13.1.

Start with the endpointer and the chunker tests. Then write `run_turn` in order: endpoint, ASR,
LLM, one chunk, first audio. Add the concurrency last.

## BREAK

1. Give the callers a long first sentence. Then switch to clause chunks. Which stage changed?
2. Make 10% of the turns meet a cold LLM. Compare the change in p50 with the change in p95.
3. Add 150 ms of network delay each way. How much does the turn grow, and why?
4. In your own code, start the LLM task with a bare `create_task` that `run_turn` neither awaits
   nor cancels. Which tests fail, and what would that leak cost in production?

The planted bug of this module is in LAB C.

## Coverage of the spec

| §06 item | Here | Left for real endpoints |
|---|---|---|
| Loop, nine events on one clock | real asyncio code, virtual clock | `time.monotonic()`; put server and client on one time base |
| Silence timeout, chunk policy, TTS streaming | experiment | same settings on your stack |
| LLM endpoint | three assumed profiles | two real endpoints, at least 20 turns each |
| Waterfall, p50/p95, shares, cut-offs | experiment | recorded turns with marked end of speech |
| Long sentence, cold LLM, slow network | experiment | cold start and network shaping on your deployment |

To go real, write a class with the same methods as `Services` (`mic`, `asr_finalize`, `llm`,
`tts`, `downlink`, `playout_fill`) around your endpoints. Then run `run_turn` with `asyncio.run`.

## Run

```bash
cd 13-voice-agent-systems/labs/lab-a-cascaded-voice-loop
python -m pytest tests -q
python experiments/run_waterfall.py       # writes results/<stamp>-waterfall/
```

## Submit

`report.md`, your `starter/`, and the `results/` directory you cite.
