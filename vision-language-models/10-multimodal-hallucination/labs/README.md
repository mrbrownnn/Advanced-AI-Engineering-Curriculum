# Vision-Language Module 10 Labs

Scaffolding for README §06. Conventions: `LABS.md` in the core track (`advanced-ai-engineering/LABS.md`).
Shared plumbing lives in `_shared/`: implementation selection and the append-only result writer
(`labkit.py`), an interval over images (`stats.py`), the synthetic world (`toy_world.py`), and a tiny
vision-language model with its checkpoints (`toy_vlm.py`, `make_checkpoints.py`). It is not part of any exercise.

| Lab | Hardware | Effort | Run |
|---|---|---|---|
| [A — CHAIR from scratch and the say-less control](lab-a-chair-say-less/) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_say_less.py` |
| [B — One output set, many POPE numbers](lab-b-one-output-many-numbers/) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_rescore.py` |
| [C — Labels, baselines and the language prior](lab-c-labels-baselines-prior/) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_labels.py`; `python experiments/run_prior.py` |
| [D — Visual contrastive decoding against matched controls](lab-d-vcd-matched-controls/) (BREAK: `starter/bugged_vcd.py`) | CPU | 4h | `python -m pytest tests -q`; `python experiments/run_pope_controls.py`; `python experiments/run_captions.py` |
| [E — Release gate for a training-side mitigation](lab-e-release-gate/) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_gate.py` |

Run each command from the lab directory, in the order A to E. The tests of each lab stand alone. The experiments reuse
earlier code: C uses B; D uses A and B; E uses A, B, C and D.
Instructor: prefix with `LAB_IMPL=solution` (PowerShell: `$env:LAB_IMPL='solution'`).
The experiments need CPU `torch`; so do the tests of Lab D.

There are no photographs in these labs. A scene is a grid of small bitmaps with noise, and the model is a transformer with
32 image tokens that learned captions, yes/no answers and colours from such scenes in a few minutes. Keep three kinds of numbers apart in every report:

- **exact rules**: parsers, count rules, baselines, the contrast and its constraint. These transfer to real evaluations;
- **measurements on the toy**: CHAIR, POPE, priors, VCD and tuning effects. They show how to measure. They are never results about LLaVA or any other named model;
- **inputs of the generator**: annotation error rates, answer styles, the 80% typical colours. The lab cannot confirm them.

You do not need to train anything. `_shared/make_checkpoints.py` documents how the three checkpoints were made. A new run on
another machine or torch version gives slightly different weights, and then slightly different numbers.
