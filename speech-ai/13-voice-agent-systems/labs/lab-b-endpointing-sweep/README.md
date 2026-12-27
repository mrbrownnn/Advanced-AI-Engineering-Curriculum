# LAB B — Endpointing and VAD Debounce Sweep

**Hardware**: CPU
**Effort**: 3h

Spec: [README §06 LAB B](../../README.md#06-engineering-labs) (Lessons 13.2 and 13.3).

## Situation

Callers complain that the agent cuts them off. A colleague wants a longer timeout, another
wants a learned end-of-turn model. Both quote one number. You will build the whole chain, from
32 ms VAD windows to the endpoint, and find out what each setting really buys.

The callers are parameter sets in `starter/traffic.py`: pause lengths, hesitation, telephone
dips, fillers, a TV in the background. Their streams are synthetic, and so is the strength of the
end-of-turn cues. **The results describe these assumptions, not real callers.** Your own pause
data replaces them in the last step.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

1. `starter/debounce.py`: the four-state machine from the code trace in Lesson 13.2, then speech
   segments and the pauses between them.
2. `starter/endpointing.py`: the pause statistics, LiveKit-style dynamic delay, one turn played
   against an endpointer, and the *effective tau* of a configuration.
3. `starter/eot.py`: a learned policy with two speeds, and the fixed timeout that matches it.

Provided: `traffic.py`, the logistic regression, and `align_cues`.

Two words with precise meanings here:

- **t_eot** runs from the true end of speech to the endpoint. It includes the VAD stop debounce.
- **delay** is the setting of the endpointer. It starts when the VAD declares silence.

## BREAK

1. Compare predicted and measured cut-offs for hesitant callers. Lesson 13.2 warns about
   correlated pauses. Check the direction of the error yourself.
2. Look at background TV. The cut-off rate goes *down*. Find the number that got worse.
3. Lower `start_secs` to 0.1. What improves for free, and what do you now let in?
4. Set the cue strength to zero. Which comparison still favours the learned policy? Decide which
   statistic you would accept in a design review.

The planted bug of this module is in LAB C.

## Coverage of the spec

| §06 item | Here | Left for your own traffic |
|---|---|---|
| `confidence`, `start_secs`, `stop_secs` | experiment 1 | the same sweep over real VAD output |
| Fixed and dynamic endpointer | experiment 2 | session logs |
| Learned model, acoustic / prosodic / text | logistic model on abstract cue scores of assumed strength | real features and labels; at least 30 recorded turns |
| Pause survival, predicted and measured P_cut, t_eot | both experiments | plot from your logs, held-out turns |
| Hesitant, 8 kHz, filler, TV | caller parameter sets | recorded calls |

## Run

```bash
cd 13-voice-agent-systems/labs/lab-b-endpointing-sweep
python -m pytest tests -q
python experiments/run_debounce.py        # writes results/<stamp>-debounce/
python experiments/run_endpointing.py     # writes results/<stamp>-endpointing/
```

## Submit

`report.md`, your `starter/`, and the `results/` directories you cite.
