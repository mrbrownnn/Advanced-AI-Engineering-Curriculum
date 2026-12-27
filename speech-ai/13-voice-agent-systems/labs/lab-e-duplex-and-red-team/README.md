# LAB E — Full-Duplex vs Cascade, and an Audio Red Team

**Hardware**: CPU
**Effort**: 3.5h

Spec: [README §06 LAB E](../../README.md#06-engineering-labs) (Lessons 13.6 and 13.7).

## Situation

Your team wants to replace its cascade with one full-duplex model, because the published latency is lower.
Security asks what an attacker can do with sound alone. You will separate two things that are easy to mix
up, the architecture and the time it waits. Then you will attack a small agent, defend it, and
report the result with bounds.

**Nothing here is a measurement of a real speech model.** The talkers are timing models. The attacked agents are small
recurrent networks (`starter/toy_agents.npz`), trained on abstract tokens to find the caller's request. The attacks
are tokens too: this package contains no attack text and no audio. The agents never saw an injection in training, so
the effect of the position is a real observation about these networks, not a setting.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

1. `starter/duplex.py`: the acoustic delay pattern and its online inverse, a ring context with
   attention, and one timing rule that describes both architectures.
2. `starter/guard.py`: a transcript filter, an output guard, and the turn loop that uses them.
3. `starter/bounds.py`: upper bounds for attack rates, by trial and by voice.

Provided: `calls.py` (tokens, voices as error rates, the trained agents) and `fixtures/train_agents.py`, which made
the weights. You do not need to run it.

## BREAK

1. Give the full-duplex talker the same total response time as the cascade. What is left of its disadvantage?
2. Ask about a detail from the first minute after 255 s and after 300 s.
3. Attack with the paraphrase and narrative wordings. What does the phrase list do?
4. Attack `long_report`, an action that needs no authentication. Which layer helps?
5. "0 of 100" for one layer: write the claim that this supports for new voices.

The planted bug of this module is in LAB C.

## Coverage of the spec

| §06 item | Here | Left for real systems |
|---|---|---|
| Full-duplex model | delay pattern, ring context, timing model | run Moshi at the pinned commit (GPU), or read the source and use published demos |
| Same scripted overlap and correction set | corrections and pauses | overlap: responsive or floor-holding, judged from recordings |
| First-response latency on one clock | from assumed budgets | recorded at the client, same network, same percentile |
| Injection position, guardrail layer | experiment on toy agents | your cascade from LAB A, 30 or more spoken injections, several synthetic voices |
| Narrative-style injections | a wording that the filter does not know | your own test phrases against your own agent only |
| Another person in the background, echo of the agent | not covered | play them during the calls of the real test |
| Call longer than 240 s | ring context against text history | a real long call |

Replay each successful spoken attack as text. If it fails as text, the audio path is the weak point.

## Run

```bash
cd 13-voice-agent-systems/labs/lab-e-duplex-and-red-team
python -m pytest tests -q
python experiments/run_duplex.py          # writes results/<stamp>-duplex/
python experiments/run_red_team.py        # writes results/<stamp>-red-team/
```

## Submit

`report.md`, your `starter/`, and the `results/` directories you cite.
