# LAB E — Instructor / BREAK Key

Open only after submitting the lab report. No planted bug in this lab.

## Reference run (clean, 120 test utterances, errors in ms, positive = late)

| Model, method | Start median [95%] | Start MAE, before -> after offset | End median [95%] | End MAE, before -> after offset |
|---|---|---|---|---|
| plain 4x, spikes | +44 [+33, +61] | 91 -> 77 | -132 [-160, -113] | 158 -> 94 |
| plain 4x, span edges | +45 [+33, +62] | 94 -> 80 | -92 [-120, -73] | 120 -> 94 |
| plain 8x, spikes | +62 [+54, +73] | 123 -> 105 | -137 [-153, -125] | 169 -> 95 |
| plain 8x, span edges | +62 [+54, +73] | 123 -> 105 | -57 [-73, -45] | 108 -> 95 |
| plain 4x, span edges, all | +56 [+49, +63] | 112 -> 88 | -115 [-126, -103] | 170 -> 116 |
| prior 4x, span edges, all | +24 [+21, +29] | 77 -> 71 | -57 [-71, -46] | 125 -> 108 |
| plain 8x, span edges, all | +62 [+55, +74] | 128 -> 109 | -59 [-73, -44] | 109 -> 95 |
| prior 8x, span edges, all | -14 [-18, -9] | 67 -> 66 | +41 [+34, +46] | 71 -> 62 |

| Model | In-word frames on blank | Greedy text fully right |
|---|---|---|
| plain 4x / prior 4x | 0.76 / 0.44 | 0.21 / 0.08 |
| plain 8x / prior 8x | 0.53 / 0.11 | 0.82 / 0.38 |

**Hypothesis: held.** The second part follows from how the two paths are defined, so it is a check, not a discovery.

- Held: spike starts are late by more than half a frame (20 ms at 4x, 40 ms at 8x). Both intervals exclude those values.
- **Held: span edges do not reduce the start error at all.** When the greedy text is right, the greedy path
  and the forced path begin a word at the same frame almost always. Lesson 5.7 shows this in its worked example.
  Forced alignment repairs missing or wrong words, not peakiness.
- For ends, span edges are one frame later than spikes (+40 or +80 ms) because the span includes its last
  frame. Here that shrinks the end error, because plain ends are early. It is arithmetic, not a better alignment.
- Words come out too short: late starts and early ends. The end error grows with word duration
  (plain 4x, all: -93, -103, -153 ms for short, middle and long words). A constant offset cannot remove that part.
- The offset removes the median bias by construction. MAE stays far above half a frame, so most of the error is spread, not bias.
- Label priors reduce the blank share, the start bias and the start MAE. They also lower recognition accuracy a lot in this toy. That
  supports the production pattern of a separate aligner. At 8x the prior model overshoots: starts are early and ends late.
- Noise (0.9): the picture is the same with somewhat larger errors. At 4x, too few utterances have the right
  greedy text (8 and 3 of 120) to score spikes, so the experiment does not report them.

These sizes belong to this toy. Its pieces cover up to a whole word, which makes long gaps between spikes. Do not compare them with the TIMIT numbers in Lesson 5.7.

## Breaks

| Break | What looks fine | What reveals it |
|---|---|---|
| one wrong word | 120 of 120 utterances align; median start error of that word 92 ms (53 ms with the right word) | log-score per frame: -0.076 right, -0.622 wrong; AUC 0.995 |
| wrong frame duration | the first word is off by only 0.09 s | the error is -25.4 s at 50.9 s: slope -0.50 s per second |
| blank 0 instead of last | 84 of 120 align without error, and MAE **improves**: 85 / 112 ms against 113 / 169 ms | log-score per frame -11.6 against -0.08; the other 36 raise ValueError |

The blank mismatch improves MAE by accident: the false blank is a label that the model never predicts, so the path
stretches real labels over the frames, and words become longer. (The two MAE values cover 84 and 120 utterances.)
A better metric after a configuration error is not evidence that the configuration is right. Check the score, and pass `blank=` explicitly.

## Note on the label-prior training

`ctc_model.train_ctc` normalises the prior-adjusted scores before `F.ctc_loss` and puts the constant back. In
PyTorch 2.16 on CPU the gradient of `ctc_loss` for scores that do not sum to 1 disagreed with finite differences, while the loss
value was right. The cause is a usage limit: `F.ctc_loss` expects
`log_softmax` output, and its backward pass relies on each frame summing to 1. From logits through `log_softmax` the
gradient is right; after subtracting log-priors it is not, until the scores are normalised again.
Without the repair, the priors made the models *more* peaky.
