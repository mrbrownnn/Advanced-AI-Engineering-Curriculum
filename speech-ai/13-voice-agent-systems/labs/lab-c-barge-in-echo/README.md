# LAB C — Barge-In and Echo Stress Test

**Hardware**: CPU
**Effort**: 3h

Spec: [README §06 LAB C](../../README.md#06-engineering-labs) (Lesson 13.4 and Incident 13.1).

## Situation

An agent that worked on headsets now runs on a speakerphone. It stops in the middle of its own
sentences. Someone also noticed that it sometimes "remembers" telling a caller things that the
caller says they never heard. You will build the echo canceller and the barge-in controller, and
put them into a closed loop: what the agent plays reaches the microphone, and what the
microphone hears can stop the agent.

All sounds are synthetic: harmonic tones for voices, noise for coughs and doors, and an assumed
room response. Transcription is simulated as one word per 300 ms of speech-like sound.
`starter/session.py` keeps a recording of the loudspeaker, so the words that were really
heard are known exactly.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

1. `starter/aec.py`: a block NLMS filter and the rule that stops it from learning when the user talks.
2. `starter/controller.py`: when to pause, resume, cancel and truncate.
3. `starter/heard.py`: heard words, the history entry, and L_stop term by term.

Provided, read them: `scene.py` (sounds, room, script), `session.py` (the loop), and
`bugged_playout.py` (the playout client).

Build in this order: `heard.py`, `controller.py`, `aec.py`. The tests in `test_session.py` need all three.

## BREAK

1. **Planted bug.** `starter/bugged_playout.py` plays every reply correctly, and most history
   entries are right. Some are not. `tests/test_break.py` stays red until you fix it in place. Use
   the event log and the recording to find out which replies are wrong before you read the code.
2. Delay the echo by 60 ms. The filter covers 32 ms. What does the agent do, and why does no
   error appear anywhere?
3. Turn the double-talk rule off, then make the loudspeaker louder. In which replies do the new false stops appear?
4. Look at the reply that follows an "early interrupt". Why can an interruption cause trouble in the *next* reply?

## Coverage of the spec

| §06 item | Here | Left for a laptop speaker and mic |
|---|---|---|
| AEC on/off | your NLMS filter, assumed room | your platform's AEC with its real reference signal |
| Minimum duration, word guard, flush, resume | experiment | same settings; words from a real recognizer |
| False barge-in rate, L_stop by term | experiment | record the speaker, mark interruptions by hand |
| Heard-text error | against the simulated recording | tone sequence through TTS, as in the hint of Lesson 13.4 |
| Orphaned streams | generation time after a dead reply | your LLM and TTS server logs |
| Coughs, slams, early and repeated interruptions, "mm-hm" | seven scripted situations | replay the script in the room |

## Run

```bash
cd 13-voice-agent-systems/labs/lab-c-barge-in-echo
python -m pytest tests -q
python experiments/run_barge_in.py        # writes results/<stamp>-barge-in/
```

## Submit

`report.md`, your `starter/` with the repaired playout client, and the `results/` directory you cite.
