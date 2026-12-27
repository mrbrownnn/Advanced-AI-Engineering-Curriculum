# LAB A — Commit Policy and Chunk-Size Frontier

**Hardware**: CPU
**Effort**: 4h

Spec: [README §06 LAB A](../../README.md#06-engineering-labs) (Lessons 11.1 and 11.3).

## Situation

An offline model is re-run on a growing buffer to make live captions. Its newest words keep
changing. A commit policy decides when a word is final. Wait longer, and captions are late.
Wait less, and wrong or half-heard words become permanent. You will build two policies and
the metrics, then map the trade-off.

**The recogniser is a simulation.** `starter/toy_recognizer.py` has no audio and no model. It
returns words with noisy times, unstable recent text and cut words, from stated random rules.
Read its docstring first. Your results are about those rules, not about Whisper.

## PREDICT gate

Fill in `report.md` sections 1-2 and commit them before you run anything in `experiments/`.

## What to build

1. `starter/commit_policies.py`: the latency interval, the seam logic that keeps a committed
   word from being committed twice, LocalAgreement-2, and AlignAtt with truncation handling.
2. `starter/metrics.py`: an edit alignment, WER, revisions, and latency from the true word end.

Provided: `toy_recognizer.py` (speech and hypotheses) and `stream.py` (the real-time loop,
buffer trimming, an ideal VAD, and a fixed-delay policy for comparison).

Start with `drop_committed`. Both policies use it.

## BREAK

The experiment runs these; you explain them.

1. Truncation handling off, at a small threshold. What enters the transcript, and can it leave?
2. Words placed exactly across chunk ends. Which policy cares?
3. Trimming off for 20 minutes with a single stream. Watch compute time per update, then the
   number of updates.

## Coverage of the spec

| §06 item | Here | Left for a real model |
|---|---|---|
| Chunk size, policy, threshold, truncation handling | experiment | the same sweep with `whisper_streaming` and `SimulStreaming` on one audio set |
| VAD control | ideal VAD that knows the word times | a real VAD with its own errors |
| Fixed-delay model | toy policy, 0.5 s | a delayed-streams model |
| Latency from word ends | exact, the simulator knows them | forced alignment |
| WER versus offline | on toy words | real transcripts |
| Compute time | assumed constants in `compute_time` | measured per update on your device |

AlignAtt shows only committed words here. Its revision count is therefore 0 by construction,
and its instability appears as errors. The spec's "revision or truncation-error rate" must be
read from the error columns.

## Run

```bash
cd 11-streaming-speech-systems/labs/lab-a-commit-policy-frontier
python -m pytest tests -q
python experiments/run_frontier.py     # about 10 s; writes results/<stamp>-frontier/
```

## Submit

`report.md`, your `starter/`, and the `results/` directories you cite.
