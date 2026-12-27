# LAB D — Endpointing, Streaming TTS, and Playout

**Hardware**: CPU
**Effort**: 4h

Spec: [README §06 LAB D](../../README.md#06-engineering-labs) (Lessons 11.5, 11.6 and 11.7).

## Situation

A voice service must decide when the caller has finished, start speaking soon, and then not
stutter. Three waits decide this: the silence timeout, the wait for text, and the playout delay. A
colleague says that the last one is handled, because "the transport has a jitter buffer". You will
measure all three, and find out what that buffer really does.

**Audio is synthetic and the links are simulated.** Turns are harmonic tones with pauses drawn from a
stated distribution (`starter/audio.py`). TTS and network times come from `starter/network.py`.

## PREDICT gate

Fill in `report.md` sections 1-2 and commit them before you run anything in `experiments/`.

## What to build

1. `starter/endpoint.py`: the timeout endpointer and its two scores, cutoff rate and latency.
2. `starter/playout.py`: words needed before synthesis, TTFA, two playout bounds, and a player that
   counts gaps.
3. `starter/reorder.py`: a packet reorder buffer with the audio rules of the aiortc class in Lesson 11.7,
   and a simple adaptive delay target to compare it with.

Provided: `audio.py` (turns, two VADs, a toy decoder with state) and `network.py` (TTS stream, links,
packets, reply texts).

Watch the clocks. In Lesson 11.6 the hold starts when the first chunk arrives. In Lesson 11.7 the
delay B starts with synthesis and already contains t_0. Do not add t_0 twice.

## BREAK

The experiments run these; you explain them. There is no planted bug in this lab.

1. The system's reply leaks into the microphone at several levels.
2. 200 ms delay bursts, and TCP against UDP with the same loss.
3. TTS slowed to rho = 1.2.
4. One packet of a sequence never arrives. Follow the frames before and after it.

## Coverage of the spec

| §06 item | Here | Left for real systems |
|---|---|---|
| VAD type | two energy VADs with 30 and 32 ms frames | Silero and WebRTC VAD on recorded conversations |
| Timeout, cutoff rate, L_end | experiment on assumed pauses | your users' pause lengths; they set the curve |
| State reset, onset WER | symbol errors of a toy decoder with a running mean | onset-word WER of a streaming ASR model |
| Text lookahead mode | word counts and TTFA arithmetic | prosody at the joins, which needs a real TTS and listeners |
| B, jitter, loss, rho | simulated | `tc netem` between a real server and client |
| Reorder buffer | same rules, one packet per frame | aiortc's `JitterBuffer(16, 4)` itself, with your packets |
| NetEq target delay | a small stand-in: a forgetting histogram and a quantile | a libwebrtc receiver under injected jitter |

## Run

```bash
cd 11-streaming-speech-systems/labs/lab-d-endpoint-playout
python -m pytest tests -q
python experiments/run_endpointing.py    # a few seconds
python experiments/run_playout.py        # a few seconds
```

## Submit

`report.md`, your `starter/`, and the `results/` directories you cite.
