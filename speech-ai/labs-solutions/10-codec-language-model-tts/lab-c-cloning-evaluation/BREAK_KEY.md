# LAB C — Instructor / BREAK Key

Open only after submitting the lab report. This lab has no planted bug; the module's
planted bug is in LAB B.

Reference run: 24 synthetic speakers, 3 texts each, 12 s per text. All numbers are from toy
models on synthetic features. SIM is SV-1 unless stated.

| Cell | System | SIM to prompt | SIM to enrolment | WER |
|---|---|---|---|---|
| any clean prompt | ground truth | 0.751 (3 s) to 0.816 (15 s) | 0.805 | 3.8% |
| 3 / 6 / 10 / 15 s, clean, correct | cautious | 0.743 / 0.868 / 0.916 / 0.937 | 0.666 / 0.744 / 0.771 / 0.783 | 0.0% in all |
| 3 / 6 / 10 / 15 s, clean, correct | eager | 0.889 / 0.929 / 0.947 / 0.956 | 0.795 / 0.801 / 0.804 / 0.804 | 0.9 / 1.9 / 2.4 / 2.8% |
| 10 s, noisy | eager | 0.985 | 0.396 | 33.5% |
| 10 s, reverberant | eager | 0.965 | 0.746 | 6.3% |
| 10 s, wrong transcript | eager | 0.965 | 0.779 | 55.7% |
| 10 s, wrong transcript | cautious | 0.924 | 0.736 | 0.5% |
| 10 s, absent transcript | eager | 0.973 | 0.786 | 2.8% |

**Hypothesis: mixed.**

- *SIM rises to about 10 s, then flattens.* Partly. The size of each step shrinks, but there
  is no knee at 10 s. "cautious" still gains 0.012 [0.008, 0.017] from 10 to 15 s. "eager"
  against the enrolment is already flat from 3 s (+0.006 [-0.004, +0.017] from 3 to 6 s).
  The position of the plateau depends on how strongly the system trusts the prompt.
- *Noisy prompts lower SIM and raise WER.* WER rises for all three systems (+2.7, +31.1 and
  +14.7 points). SIM falls by about 0.4 against a clean enrolment, but **rises** against the
  noisy prompt (+0.037 [+0.028, +0.047] for "eager"). The output copies the channel, and the
  SV model hears the channel. The hypothesis names the clean enrolment, so its SIM half holds here;
  against the prompt, the definition in Lesson 10.2, it would be false.
- *Wrong transcripts raise WER more than they lower SIM.* The two have different units, so
  compare each with its own scale. For "eager" WER goes from 2.4% to 55.7% while SIM to the
  enrolment loses 0.025. For "cautious" the claim is doubtful: +0.5 points of WER and -0.035
  SIM. A SIM-only gate would pass the broken "eager" output.

## Expected answers

- SIM above ground truth: yes, against the prompt (rho up to 1.17 with clean 15 s prompts and
  2.55 with noisy ones, SV-1). Two real recordings differ in session; the output copies the
  session of the prompt. The noisy ground-truth row is only 0.386, so a ratio alone can also
  mislead.
- WER below ground truth: the toy output is closer to the average voice than the speaker is,
  and the recogniser was trained on many voices. It is not evidence of better speech.
- SV swap: for the same output raw SIM moves by up to 0.13 (cautious, noisy, to prompt:
  0.968 against 0.840). For the noisy ground-truth row it moves from 0.386 to 0.253. The order
  of the systems is the same under all four measures in 4 of 10 cells. With SIM to the enrolment, "eager" is first
  in all ten cells under both SV models.
- Long paragraph, "eager, fading": the whole file scores 0.760, close to 0.816 and 0.825 for
  the others. The six 10 s pieces are 0.784, 0.729, 0.625, 0.419, 0.385 and 0.199.
- Rules that transfer: name the reference recording, keep the ground-truth row, pair by
  speaker, report WER next to SIM, and report pieces for long outputs. Effect sizes do not
  transfer.
- The first settings of the toy speakers gave a ground-truth WER of 13%, too high for a
  usable reference. Speaker, session and floor parameters were lowered once for that
  reason, after a first look at all cells. So this run is not a blind test of the hypothesis.
