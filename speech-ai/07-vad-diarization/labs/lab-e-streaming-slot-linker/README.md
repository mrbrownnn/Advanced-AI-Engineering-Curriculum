# LAB E — Streaming Diarization Above the Slot Cap

**Hardware**: CPU
**Effort**: 3h

Spec: [README §06 LAB E](../../README.md#06-engineering-labs) (Lesson 7.5).

## Situation

Your live captions use a streaming diarizer with four output slots. A customer with eight-person
meetings complains about wrong names. You cannot retrain the model. You can add a small linker
behind it that only changes names. Before you ship it, show that the error really is about
names, that the linker touches nothing else, and where it stops working.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

1. `starter/linker.py`: an online linker that gives every run of slot activity a global label, the
   relabeled activity, and the check that no frame gained or lost a speaker.
2. `starter/breakdown.py`: DER pooled over sessions, the split at the cap, the share of the
   increase that each component explains, and the best that four fixed names can reach.

Provided, read it: `../_shared/slotkit.py` simulates conversations and a four-slot diarizer, and has a
frame-level scorer.

**The slot outputs are simulated.** The reuse rule (a new voice takes the most similar silent slot)
is an assumption. So "error above the cap is confusion" is partly built in. The linker's result, its
failure, and the miss and false-alarm check are not. Compare no number with the Sortformer results
in Lesson 7.5.

## Experiment

`run_slot_cap.py` picks a threshold on development sessions and freezes it. It then scores 70
sessions with 2 to 10 speakers, twice: once with ordinary turns, once with turns of about 1 s or less.
Arms: slots used as names, the linker, the linker without its minimum length, the linker without
the cannot-link rule, and the true speaker per run as a reference point.

## BREAK

- Many short turns: the spec's falsifier asks whether miss or false alarm move. Also look at DER.
- `cannot_link=False`: two active runs may now share a name. Which component changes, in which
  direction, and why is that no longer "relabel only"?
- Compare `min_new = 15` frames and `0` on short turns, below and above the cap.

This lab has no planted bug; Lab D has one.

## Coverage of the spec

| §06 item | Here | Left for a real model |
|---|---|---|
| Speakers per session, slot count | 2-10 speakers, 4 slots; change `SLOTS` yourself | a four-speaker streaming checkpoint on sessions with references |
| Linker on or off | experiment | the same linker on real slot output and real embeddings |
| DER parts above and below the cap | experiment | scored by the Lab D scorer under a stated convention |
| Miss and FA equality | exact check per frame | the same check on real output |

Latency belongs to Speech Module 11. The linker here waits for the end of a run before it names it;
a live system has to decide earlier.

## Run

```bash
cd 07-vad-diarization/labs/lab-e-streaming-slot-linker
python -m pytest tests -q
python experiments/run_slot_cap.py   # about 4 s
```

## Submit

`report.md`, your `starter/`, and the `results/` directory you cite.
