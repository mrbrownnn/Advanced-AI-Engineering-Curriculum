# Speech Module 08 — Acoustic Models for Text-to-Speech

## 00 Why This Module Exists

An acoustic model does not "speak". It turns a symbol sequence into a matrix of acoustic frames (usually a log-mel spectrogram) whose **length**, **alignment to the symbols**, and **variation** it must decide.
- How long the output is, and which frames belong to which phoneme, is the central engineering decision. Each model family answers it differently: an attention decoder decides frame by frame, a duration predictor decides per phoneme, a monotonic alignment search learns durations without an external aligner, and a filler-token flow model is only told the total length.
- Most production TTS failures that are not vocoder artifacts are failures of that decision: words skipped or repeated, audio cut off, a short reply stretched to two seconds, a sentence read too fast because the prompt was in another script.

```mermaid
flowchart LR
    T["raw text"] --> FE["text front-end<br/>normalize + G2P"] --> AM["acoustic model<br/>symbols -> mel frames"] --> V["vocoder<br/>(Speech Module 09)"] --> W["waveform"]
    D["length / alignment decision"] -.-> AM
```
- Legend: G2P: grapheme-to-phoneme conversion; mel frames: log-mel spectrogram columns, one per hop of $h$ samples.

This module covers the text front-end (normalization, G2P, phonemizer contracts), Tacotron 2 attention decoding, FastSpeech 2 duration/variance prediction, monotonic alignment search, VITS, and flow-matching acoustic models (Matcha-TTS, F5-TTS) including their 2025–2026 few-step successors.
- Sampling, hop, and mel features are prerequisites from Speech Modules 01–02.
- Neural vocoders (HiFi-GAN, BigVGAN, Vocos), mel-inversion mismatch, and vocoder real-time factor belong to Speech Module 09. Here the vocoder is a fixed downstream contract: same sample rate, hop, and mel definition.
- Codec-token language-model TTS (VALL-E, CosyVoice), zero-shot cloning policy, consent, and watermarking belong to Speech Module 10. F5-TTS is taught here because it generates mel frames with flow matching, not codec tokens.
- Streaming/chunked TTS and time-to-first-audio belong to Speech Module 11; MOS, UTMOS, speaker similarity, and round-trip WER definitions belong to Speech Module 12.

**Research cutoff:** 2026-11-29. Pinned code was read with `gh api` on 2026-11-29 (dossier) and the files used in the code traces were re-read at the same commits on 2026-11-30. Paper sections were read from full text where the registry says so; 2025–2026 items are abstract-level. A verification pass on 2026-12-01 re-read the issue-tracker reports, venues, the Tacotron 2 and PolyNorm tables, VITS `train.py`, Matcha `generate_path`, and the F5-TTS batch-inference function at the same commits. Only the search-seen 2025–2026 papers in §05 remain `TODO_VERIFY`.

**Module Orientation**

- **Engineering problem:** produce the right number of acoustic frames, aligned to the right symbols, with controllable variation, at a known compute cost, from text that the front-end has turned into the right symbols.
- **What you will do:** audit a text front-end;
  - trace an autoregressive attention decoder to its stop rule and its hard cap;
  - compute FastSpeech 2 and VITS durations by hand from pinned code;
  - run monotonic alignment search on a small matrix;
  - derive the conditional flow-matching path and count network evaluations under guidance;
  - reproduce F5-TTS's total-length rule and break it with short and mixed-script text;
  - and diagnose a length-related TTS regression.
- **Environment:** Python 3.10+ with PyTorch; CPU suffices for front-end, duration, MAS, and arithmetic work. Labs C–E use a pretrained Matcha-TTS, VITS, or F5-TTS checkpoint; a consumer GPU or Colab helps. Record model checkpoint, commit, sampler settings, seed, and vocoder.
- **Evidence rule:** separate source observations (**O**), derivations (**D**), and hypotheses to test (**H**). Quality and speed numbers from papers are author-reported and scoped to their hardware, data, and vocoder.
- **If You Only Have One Week**: Lessons 8.1, 8.3, and 8.7. They cover the front-end contract, explicit duration control, and the current flow-matching default with its length rule; attention decoding, MAS, and VITS explain why those designs exist.

## 01 Baseline Assumptions

- Speech Module 01: sample rate, hop, frame rate $f_s/h$, resampling.
- Speech Module 02: STFT, log-mel features, and feature-extractor parity (a model's mel definition is part of its contract).
- Core Module 00: paired comparisons and uncertainty; core Module 02/04: latency measurement and real-time factor as a ratio of compute time to audio time.
- Mathematical prerequisites: softmax attention, dynamic programming, log-likelihood of a Gaussian, ordinary differential equations and Euler integration, KL divergence at the level of "a regularizer between two distributions".

## 02 Target Mastery

```yaml
depth_contract:
  conceptual: REQUIRED
  mechanistic: REQUIRED
  mathematical: REQUIRED
  quantitative: REQUIRED
  implementation: REQUIRED
  source_code: REQUIRED
  instrumentation: REQUIRED
  experimental: REQUIRED
  statistical: SELECTIVE
  production_reasoning: REQUIRED
  failure_analysis: REQUIRED
  falsification: REQUIRED
  security: SELECTIVE
  economics: SELECTIVE
  architecture_tradeoff: REQUIRED
  research_connection: REQUIRED

estimated_effort:
  instruction: 6h
  guided_practice: 3h
  labs: 18h
  assessment: 3h
  source_trace: 2h
  total: 32h
```

Lesson instruction totals 360m and guided practice 180m. LABs A–E total 18h (3 + 4 + 3 + 4.5 + 3.5). The source-trace budget covers the five pinned repositories, read statically.

The learner must be able to state how each model family decides output length and alignment, compute that decision by hand from pinned code, count the network evaluations it costs, predict which failure each family is prone to, and choose and defend an acoustic model for a workload with measured evidence.

### LAYER 1: KNOWLEDGE / INSTRUCTIONAL LAYER

## 03 Knowledge Map

```mermaid
flowchart TD
    TXT["<b>Text front-end</b><br/>normalize, G2P, symbol IDs"]
    AR["<b>Attention AR decoder</b><br/>Tacotron 2: stop gate decides length"]
    DUR["<b>Explicit durations</b><br/>FastSpeech 2: external aligner targets"]
    MAS["<b>Monotonic alignment search</b><br/>Glow-TTS / VITS / Matcha: learned targets"]
    FILL["<b>Total length only</b><br/>F5-TTS: filler tokens, infilling"]
    GEN["<b>Frame generator</b><br/>MSE decoder / VAE+flow+GAN / flow matching"]
    MEL["mel frames to vocoder<br/>(Speech Module 09)"]

    TXT --> AR --> MEL
    TXT --> DUR --> GEN
    TXT --> MAS --> GEN
    TXT --> FILL --> GEN
    GEN --> MEL
```
- Legend: AR: autoregressive (one frame per step, conditioned on previous frames); MAS: monotonic alignment search; VAE: variational autoencoder.

Keep three decisions separate when diagnosing:

1. **Symbol decision:** which phonemes/characters reach the model (front-end; deterministic).
2. **Length/alignment decision:** how many frames, and which frames each symbol covers (stop gate, duration predictor, MAS-trained predictor, or a total-length rule).
3. **Content decision:** what each frame sounds like given its alignment (decoder, flow, sampler steps, guidance, noise scale).

A skipped word can come from decision 1 (the word never became phonemes), 2 (its phonemes got zero frames or attention jumped past them), or 3 (frames were allocated but rendered unintelligibly). The lessons follow that order.

```mermaid
flowchart LR
    L1["8.1 front-end"] --> L2["8.2 attention AR"] --> L3["8.3 explicit durations"] --> L4["8.4 MAS"] --> L5["8.5 VITS"] --> L6["8.6 flow matching"] --> L7["8.7 F5-TTS + few-step"]
```

## 04 Lessons

### Lesson 8.1 — The Text Front-End: Normalization, G2P, and the Symbol Contract

**Engineering Question:**
Which part of a pronunciation error is fixed before any neural network runs, and what exact symbol sequence does the acoustic model receive?

**Concepts & Definitions:**

- **Text normalization (TN):** rewriting written forms into speakable words: numbers, dates, currency, units, abbreviations, URLs. "$5.20" → "five dollars twenty cents"; "Dr." → "doctor" or "drive" by context.
- **Grapheme-to-phoneme (G2P):** mapping words to phoneme symbols, by lexicon lookup, rules, or a learned model. Systems that feed characters directly (F5-TTS) move pronunciation into the acoustic model.
- **Phonemizer contract:** VITS and Matcha-TTS both call the `phonemizer` package with the eSpeak backend for English. At the pinned VITS commit `english_cleaners2` runs `convert_to_ascii`, lowercasing, abbreviation expansion, then `phonemize(text, language='en-us', backend='espeak', strip=True, preserve_punctuation=True, with_stress=True)` (**O**, CLM-024). The trained model's symbol inventory is therefore tied to one eSpeak voice, one punctuation policy, and stress marks.
- **Blank interspersing:** with `add_blank: true` (VITS `ljs_base.json`), a blank ID 0 is inserted between every symbol and at both ends, so $L$ symbols become $2L+1$ (**O**, CLM-009).
- **Symbol vs byte length:** a model or rule that measures text by UTF-8 bytes counts one ASCII character as 1 and one CJK character as 3 (Lesson 8.7).
- The VITS paper treats text normalization and phonemization as preprocessing outside the model (**O**, CLM-008).

**Mechanism Explanation:**

The front-end is a deterministic function of the input text and the library versions. The same input always yields the same symbols, so its errors are **reproducible**: if the wrong word is in the normalized text or the wrong phoneme is in the phoneme string, no acoustic-model setting can repair it. Acoustic-model errors are often stochastic (sampling noise, dropout at inference in Tacotron 2, Lesson 8.2). This is the first diagnostic split.

Three properties make the front-end a contract rather than a utility:
1. **Training/inference parity.** The symbol inventory, stress marks, punctuation, and blank policy at inference must equal those used to build the training filelist. Upgrading eSpeak can change phoneme strings for the same word.
2. **Lossy pre-steps.** `convert_to_ascii` transliterates non-ASCII characters before phonemization, so accented names and non-Latin scripts are altered before G2P sees them (**O**, CLM-024).
3. **Coverage.** Rule-based TN is predictable but incomplete. PolyNorm (2025) measures round-trip WER on its own eight-language benchmark (author-reported, **O**, CLM-023):
   - its rule-based production baseline, which "predates our benchmark and was not tuned to it", scores 9.72–17.49%;
   - few-shot GPT-4o scores 4.17–7.88%, lower than the baseline in all eight languages;
   - GPT-4o-mini is lower in seven, but not in Lithuanian (10.54% vs 10.04%). "LLM beats rules" therefore depends on which LLM.
   - A neural normalizer's errors are also of a different kind. Sproat and Jaitly's RNN normalization challenge reports that such errors "would convey completely the wrong message if such a system were deployed in a speech application", and filters them with a simple FST-based grammar (**O**, CLM-032, abstract-level).

**Quantitative Model / Derivation:**

The symbol length seen by the encoder and the frame count it must produce:

$$
L_{\text{enc}} = \begin{cases} 2L + 1 & \text{blanks interspersed} \\ L & \text{otherwise} \end{cases}, \qquad
N_{\text{frames}} = \left\lceil \frac{D\,f_s}{h} \right\rceil, \qquad r = \frac{N_{\text{frames}}}{L}
$$

where:

- $L$ is the number of phoneme (or character) symbols after the front-end;
- $L_{\text{enc}}$ is the encoder input length;
- $D$ is the target duration in seconds and $f_s$ the sample rate in Hz;
- $h$ is the hop in samples (one mel frame per hop);
- $N_{\text{frames}}$ is the number of mel frames the acoustic model must emit;
- $r$ is the mean frames per symbol, the quantity every duration model in this module distributes.

*Step-by-step.*
1. `intersperse` builds a list of $2L+1$ blanks and writes the $L$ symbols into the odd positions (**O**, CLM-009), giving $2L+1$.
2. $D f_s$ samples at $h$ samples per frame needs $\lceil D f_s / h\rceil$ frames; the vocoder output is a whole number of hops, trimmed at the tail.
3. $r$ connects them: if a model's durations sum to fewer frames than speech needs, it speaks fast; if more, slowly.

**Break cases:**
- "1/2" read as "January second"; "2026" read digit by digit in a year context;
- a product name with "é" transliterated by `convert_to_ascii` before G2P;
- an upgraded eSpeak changing phoneme strings while the checkpoint stays the same;
- punctuation stripped at inference but preserved in training (pauses vanish).

**Worked Example (synthetic, frame budget and symbol rate):**
*Input.* A VITS-style LJ Speech configuration: $f_s=22{,}050$ Hz, $h=256$ (**O**, CLM-009). An utterance of 10 s whose front-end yields $L=120$ phonemes.

*Steps.*
- Frame rate: $22{,}050/256 = 86.13$ frames/s (**D**, CLM-003).
- Frames: $\lceil 220{,}500/256\rceil = \lceil 861.33\rceil = 862$.
- Encoder length with blanks: $2\cdot120+1 = 241$.
- Mean frames per phoneme: $862/120 = 7.18$, i.e. about 83 ms per phoneme.

*Result.* The acoustic model receives 241 IDs and must emit an $862\times80$ mel matrix. A front-end that drops one word of 4 phonemes removes about 29 frames of planned speech; no later stage knows the word existed.

*Interpretation and limits.* The 120-phoneme figure is synthetic. Real phoneme rates vary by speaker and language; measure them on your data.

**Knowledge Check:** A transcript says "Call 555-0123 at 3:30 pm." Which errors would appear in the normalized text, which in the phoneme string, and which only after synthesis?

**Guided Practice:** Run 20 sentences with numbers, dates, currency, units, abbreviations, an accented name, and a URL through a VITS or Matcha cleaner. Log raw text, normalized text, phoneme string, and symbol count with and without blanks.

**Feedback Contract:**
- *Expected Evidence*: a table of input → normalized → phonemes → $L$, $2L+1$; at least one error located before any audio exists; the accented name shown before and after `convert_to_ascii`.
- *Common Failure*: judging the front-end by listening, which mixes deterministic and stochastic errors.
- *Diagnostic Hint*: if the wrong word or phoneme is visible in the logged string, the acoustic model is not the cause.
- *Concept to Revisit*: Phonemizer contract; training/inference parity.

**Learning Outcome:** Locate a pronunciation error in the front-end or after it, and state the exact symbol sequence and frame budget for an utterance.

*(Effort: 45m instruction, 25m practice)*

### Lesson 8.2 — Tacotron 2: Attention Decoding and the Stop Gate

**Engineering Question:**
When the model itself decides when to stop, what controls output length, and what happens when that decision never comes?

**Concepts & Definitions:**

- **Tacotron 2:** an attention-based sequence-to-sequence network that predicts mel frames from characters, followed by a separately trained vocoder (WaveNet in the paper) (**O**, CLM-001).
- **Location-sensitive attention:** attention energies use the cumulative attention weights from previous decoder steps as an extra input, encouraging the alignment to move forward consistently (**O**, CLM-001).
- **Stop token (gate):** a scalar predicted with each frame; generation completes at the first frame whose stop probability exceeds a threshold (**O**, CLM-001). At the pinned NVIDIA commit, `gate_threshold=0.5` and `max_decoder_steps=1000` (**O**, CLM-002).
- **Prenet dropout at inference:** the pinned `Prenet.forward` calls `F.dropout(..., p=0.5, training=True)`, so dropout stays on at inference and output is stochastic by design (**O**, CLM-002).
- **Reported quality (paper Table 1, author-reported):** MOS 4.526 ± 0.066 for Tacotron 2 vs 4.582 ± 0.053 for ground-truth recordings, 4.341 ± 0.051 for WaveNet on linguistic features, 4.166 ± 0.091 concatenative, 4.001 ± 0.087 for Tacotron with Griffin-Lim, 3.492 ± 0.096 parametric; the authors describe it as "comparable to that of the ground truth audio" (**O**, CLM-001). These numbers belong to the paper's internal dataset, 24 kHz WaveNet, and raters, not to the NVIDIA checkpoint.
- **Paper vs repository framing:** the paper uses 50 ms frames with a 12.5 ms hop (Hann window) and a 24 kHz WaveNet; the NVIDIA repository uses 22,050 Hz, hop 256, window 1024, 80 mels, 0–8000 Hz (**O**, CLM-001, CLM-002). They are two different configurations.

**Mechanism Explanation:**

At each decoder step $i$ the model attends over encoder states $h_j$ to build a context vector, then predicts frame $i$ and a gate logit. Generation is a loop with two exits: the gate fires, or the step count reaches the cap.

```mermaid
flowchart TD
    S["decoder step i<br/>prenet(prev frame), dropout on"] --> A["location-sensitive attention<br/>uses cumulative weights"]
    A --> P["predict mel frame i + gate logit"]
    P --> G{"sigmoid(gate) > 0.5?"}
    G -- "yes" --> STOP["stop: length = i"]
    G -- "no" --> C{"frames == max_decoder_steps?"}
    C -- "yes" --> WARN["print warning, stop at cap"]
    C -- "no" --> S
```
- Legend: gate: stop-token logit; prenet: two dropout-ReLU layers applied to the previous frame.

At the pinned commit the inference loop checks `if torch.sigmoid(gate_output.data) > self.gate_threshold: break` and otherwise `elif len(mel_outputs) == self.max_decoder_steps: print("Warning! Reached max decoder steps")` before breaking (**O**, CLM-002). The location layer convolves the concatenation of the previous attention weights and `attention_weights_cum`, which is updated by adding each step's weights.

Nothing in soft attention forces strict monotonicity. If attention stalls on one encoder position the model repeats; if it jumps, it skips; if the alignment never reaches the end of the text, the gate may never fire and the loop runs to the cap (**H**, CLM-026).

**Quantitative Model / Derivation:**

Location-sensitive attention energy for decoder step $i$ and encoder position $j$, in the form implemented by the pinned code's attention layer:

$$
e_{i,j} = v^{\top}\tanh\!\big(W q_i + V h_j + U f_{i,j}\big), \qquad
\alpha_{i,j} = \frac{\exp(e_{i,j})}{\sum_{k}\exp(e_{i,k})}, \qquad
f_i = F * [\alpha_{i-1};\ \textstyle\sum_{m<i}\alpha_m]
$$

where:

- $q_i$ is the attention-RNN state at step $i$ (dimension 1024 in `hparams.py`);
- $h_j$ is the encoder output for symbol $j$; $V h_j$ is precomputed once ("processed memory");
- $f_{i,j}$ is the location feature at position $j$: a 1-D convolution $F$ (32 filters, kernel 31) over the previous weights and the cumulative weights, then a linear map $U$;
- $W$, $V$, $U$ project into the 128-dimensional attention space and $v$ maps to a scalar energy;
- $\alpha_{i,j}$ are the attention weights, summing to 1 over $j$.

*Step-by-step.*
1. Without $f$, the energy depends only on the content of $q_i$ and $h_j$; two identical words in a sentence look identical, so attention can jump between them.
2. The cumulative term $\sum_{m<i}\alpha_m$ records which positions have already been "spent"; the convolution lets the energy prefer positions just after the mass of past attention.
3. This biases, but does not guarantee, forward movement: the softmax can still put mass anywhere (**D**, CLM-003).
4. Length is decided only by the gate: $N = \min\{i : \sigma(g_i) > 0.5\}$, capped at $N_{\max}=1000$. Since $\sigma(g)>0.5 \iff g>0$, the stop rule is "first positive gate logit".

The cap in seconds is $N_{\max}\,h / f_s$:

$$
T_{\text{cap}} = \frac{1000 \times 256}{22{,}050} = 11.61\ \text{s}
$$

where $N_{\max}=1000$ is `max_decoder_steps`, $h=256$ the hop, and $f_s=22{,}050$ Hz (**D**, CLM-003).

**Break cases:**
- a 15 s sentence is cut at 11.61 s with "Warning! Reached max decoder steps";
- a never-firing gate on a short sentence produces 11.6 s of babble after the words;
- repeated phrases ("very very very") make attention loop;
- a "deterministic" regression test fails because prenet dropout is on at inference.

**Worked Example (frame rates and cap):**
*Input.* Paper framing: 24 kHz, 12.5 ms hop. Repository framing: 22,050 Hz, hop 256, `max_decoder_steps=1000`.

*Steps.*
- Paper hop: $24{,}000\times0.0125 = 300$ samples → $80$ frames/s → a 10 s utterance is 800 frames.
- Repository hop 256 → $86.13$ frames/s → a 10 s utterance is 862 frames.
- Repository cap: $1000\times256/22{,}050 = 11.61$ s.
- A 15 s sentence needs $\lceil 15\times86.13\rceil = 1292$ frames, above the cap by 292 frames (3.39 s).

*Result.* Any request longer than about 11.6 s of speech is truncated by construction, independent of model quality. A checkpoint trained under one framing cannot be served under the other.

*Interpretation and limits.* The cap is a safety stop, not a length model; raising it only lets runaway generations run longer. The production remedy is sentence splitting plus a length sanity check (frames per phoneme).

**Knowledge Check:** Why does raising `max_decoder_steps` fix long sentences but worsen the cost of a never-firing gate? Why does a fixed random seed not make the pinned Tacotron 2 inference fully reproducible?

**Guided Practice:** (a) For a 6 s target at 22,050/256, compute the frames and the fraction of the cap used. (b) With a pinned Tacotron 2 checkpoint, synthesize 30 sentences of 2–20 s; log frames, the cap warning, and frames-per-phoneme; plot the attention alignment of the worst case.

**Feedback Contract:**
- *Expected Evidence*: (a) $\lceil 6\times22{,}050/256\rceil = \lceil 516.80\rceil = 517$ frames, $51.7\%$ of the cap. (b) A table whose cap-hit rows coincide with long inputs or non-diagonal alignments.
- *Common Failure*: treating the warning as harmless; comparing a paper MOS with a repository checkpoint trained under different framing.
- *Diagnostic Hint*: if output length equals exactly 1000 frames, the gate did not fire.
- *Concept to Revisit*: Stop gate; location-sensitive attention.

**Learning Outcome:** Predict the length behavior of an attention TTS decoder from its stop rule and cap, and detect runaway or truncated generations from logs.

*(Effort: 50m instruction, 25m practice)*

### Lesson 8.3 — FastSpeech 2: Explicit Durations and the Variance Adaptor

**Engineering Question:**
If a model predicts how many frames each phoneme gets, where do the training targets come from, and what does the inference-time rounding do to length and control?

**Concepts & Definitions:**

- **FastSpeech 2:** a non-autoregressive model that expands phoneme hidden states to frame length with predicted durations, and conditions on predicted pitch and energy (**O**, CLM-004).
- **Duration targets:** obtained from the Montreal Forced Aligner instead of an autoregressive teacher's attention (FastSpeech 1), which the paper reports gives a 3x training speed-up over FastSpeech (**O**, CLM-004).
- **One-to-many problem:** many speech variations correspond to the same text; pitch and energy inputs give the decoder some of that information (**O**, CLM-004).
- **Energy:** the L2 norm of the STFT magnitude of each frame, quantized into 256 values (**O**, CLM-004). The paper predicts pitch in a continuous-wavelet domain; the `ming024/FastSpeech2` implementation predicts normalized pitch directly (**O**, CLM-005).
- **Length regulator:** repeats each phoneme's hidden vector $d_k$ times. In the pinned code, `LengthRegulator.expand` uses `vec.expand(max(int(expand_size), 0), -1)` (**O**, CLM-005).
- **Duration control** `d_control`: multiplies the rounded prediction (below).

**Mechanism Explanation:**

Training uses targets: the duration predictor regresses $\log(d+1)$ (`log_duration_targets = torch.log(duration_targets.float() + 1)` in `model/loss.py`), and the length regulator uses the aligner's integer durations. Inference uses predictions:

```text
duration_rounded = clamp(round(exp(log_d) - 1) * d_control, min=0)   # VarianceAdaptor.forward
frames_k          = int(duration_rounded_k)                            # LengthRegulator.expand
```

(**O**, CLM-005.) Length is now a sum the engineer can inspect before decoding: $N=\sum_k \text{frames}_k$. Robustness to skipping and repetition follows because each phoneme gets its own block of frames; the cost is that durations are deterministic, so prosody comes out averaged unless pitch/energy carry variation.

A detail visible only in code: for `phoneme_level` features the pinned `VarianceAdaptor.forward` passes `p_control` to `get_energy_embedding`, while the `frame_level` branch passes `e_control` (**O**, CLM-005). With the LJ Speech config (phoneme level), changing `e_control` has no effect and changing `p_control` scales both pitch and energy.

**Quantitative Model / Derivation:**

$$
\hat d_k = \max\!\big(0,\ \operatorname{round}(e^{\ell_k}-1)\cdot c\big), \qquad
n_k = \lfloor \hat d_k \rfloor, \qquad N = \sum_{k=1}^{L} n_k
$$

where:

- $\ell_k$ is the predicted log-duration of phoneme $k$, trained against $\log(d_k+1)$;
- $c$ is `d_control` (1.0 default; $>1$ slower, $<1$ faster);
- $\hat d_k$ is `duration_rounded` (a float when $c$ is not an integer);
- $n_k$ is the number of frames the length regulator actually emits (`int()` truncates toward zero for non-negative values);
- $N$ is the output frame count.

*Step-by-step.*
1. $e^{\ell}-1$ inverts the $\log(d+1)$ training target.
2. Rounding happens **before** scaling, so a phoneme with predicted $0.49$ frames becomes $0$ and stays $0$ at any $c$.
3. Scaling by a non-integer $c$ then truncation by `int()` biases every phoneme down by up to one frame, so $N \le c\cdot\sum_k \operatorname{round}(e^{\ell_k}-1)$ (**D**, CLM-006).
4. A phoneme with $n_k=0$ is silently removed from the output: its hidden state is never expanded.

**Break cases:**
- short function-word phonemes rounding to 0 frames and vanishing;
- `d_control=1.2` producing less than 1.2x length;
- `e_control` ignored for phoneme-level energy;
- aligner failures (wrong MFA dictionary, unaligned words) creating bad training targets that the predictor learns faithfully.

**Worked Example (code trace, synthetic predictions):**
*Input.* Four phonemes with predicted log-durations $\ell = [2.3, 1.1, 0.4, 3.0]$.

*Steps.*
- $e^{\ell}-1 = [8.974, 2.004, 0.492, 19.086]$ → rounded $[9, 2, 0, 19]$, $N=30$ frames at $c=1$.
- At $c=1.2$: $\hat d = [10.8, 2.4, 0.0, 22.8]$ → `int()` gives $[10, 2, 0, 22]$, $N=34$.
- Naive expectation $1.2\times30 = 36$; actual 34, ratio $34/30 = 1.133$.
- At 86.13 frames/s, 30 frames = 0.348 s.

*Result.* The third phoneme is dropped at every speed. The requested 20% slow-down is delivered as 13.3% on this sequence (**D**, CLM-006).

*Interpretation and limits.* The predictions are synthetic; the arithmetic is the pinned code's. Real sequences have many phonemes, so truncation bias averages to roughly half a frame per phoneme with non-integer products, which can be measured exactly from the returned `mel_len`.

**Knowledge Check:** Why can no value of `d_control` restore a phoneme whose rounded duration is 0? Where would you move the multiplication to make `d_control` behave proportionally?

**Guided Practice:** (a) Recompute the example at $c=0.8$. (b) With a pinned FastSpeech 2 checkpoint, synthesize 50 sentences at $c\in\{0.8,1.0,1.2\}$; log per-phoneme durations, count zero-frame phonemes, and compare achieved vs requested length ratios.

**Feedback Contract:**
- *Expected Evidence*: (a) $\hat d=[7.2,1.6,0,15.2]$ → $[7,1,0,15]$, $N=23$, ratio $23/30=0.767$ vs requested $0.8$. (b) A table of zero-frame counts and achieved ratios per $c$.
- *Common Failure*: reading `duration_rounded` (float) as the frame count; assuming `e_control` works at phoneme level.
- *Diagnostic Hint*: compare `mel_len` with `sum(duration_rounded)`; any difference is truncation.
- *Concept to Revisit*: Length regulator; one-to-many.

**Learning Outcome:** Compute the exact frame count and control behavior of an explicit-duration model from its code, and identify silently dropped phonemes.

*(Effort: 45m instruction, 25m practice)*

### Lesson 8.4 — Monotonic Alignment Search: Learning Durations Without an External Aligner

**Engineering Question:**
How can a model obtain duration targets from its own likelihood, and what constraints does that search impose?

**Concepts & Definitions:**

- **Monotonic alignment search (MAS):** introduced in Glow-TTS, it finds the hard, monotonic, non-skipping alignment between text and speech frames that maximizes the data likelihood, so no external aligner is needed (**O**, CLM-007).
- **Monotonic, non-skipping:** frame $j$ is assigned to exactly one symbol; symbol indices never decrease along frames; every symbol gets at least one frame; the first frame maps to the first symbol and the last to the last.
- VITS reuses MAS with the likelihood given by its flow-transformed latent and the prior from the text encoder (**O**, CLM-008). Matcha-TTS also trains durations with MAS (`monotonic_align.maximum_path` in `matcha_tts.py`) (**O**, CLM-012).
- **Duration from alignment:** $d_i = $ number of frames assigned to symbol $i$; a separate predictor learns $d_i$ (a regression on $\log d_i$, or, for VITS's default stochastic predictor, a likelihood over $d_i$).

**Mechanism Explanation:**

During training, the text encoder outputs a Gaussian $(\mu_i,\sigma_i)$ per symbol. For every pair (symbol $i$, frame $j$) the log-likelihood of frame representation $z_j$ under symbol $i$'s Gaussian is computed (`neg_cent` in VITS `SynthesizerTrn.forward`, the four-term expansion of a diagonal Gaussian log-density). MAS then runs a dynamic program over this matrix, the result is detached (no gradient through the search), and the durations it implies become training targets (**O**, CLM-009, CLM-012):
- VITS with its default `use_sdp=True` (not overridden in `ljs_base.json`) trains the stochastic duration predictor by its flow negative log-likelihood of the MAS durations `w`. Only the deterministic predictor (`use_sdp=False`) regresses `logw_ = torch.log(w + 1e-6) * x_mask` with a squared error.
- Matcha regresses `torch.log(1e-8 + torch.sum(attn, -1))`.

At inference there is no speech, so MAS cannot run; the trained duration predictor supplies $d_i$ and `generate_path` builds the hard alignment from cumulative durations.

**Quantitative Model / Derivation:**

$$
Q_{i,j} = \max\big(Q_{i-1,j-1},\ Q_{i,j-1}\big) + \log \mathcal{N}\!\big(z_j;\ \mu_i,\ \sigma_i\big), \qquad Q_{1,1} = \log\mathcal N(z_1;\mu_1,\sigma_1)
$$

where:

- $i \in \{1..L\}$ indexes symbols and $j\in\{1..T\}$ indexes frames, with $T\ge L$;
- $Q_{i,j}$ is the best total log-likelihood of an alignment of frames $1..j$ that ends with frame $j$ on symbol $i$;
- $Q_{i-1,j-1}$ is "frame $j$ starts a new symbol"; $Q_{i,j-1}$ is "frame $j$ continues symbol $i$";
- entries that would skip a symbol ($i>j$) are $-\infty$;
- the alignment is recovered by backtracking from $Q_{L,T}$.

*Step-by-step.*
1. Each frame either stays on the current symbol or advances by exactly one, which is monotonicity and non-skipping.
2. The DP is $O(LT)$ time; it runs on CPU in Cython in both repositories.
3. Because the alignment is hard and maximizes likelihood under the model's current prior, early in training it is noisy; the prior and the alignment improve together (**D**, CLM-010).
4. MAS cannot produce zero durations, but the inference-time predictor can (Lesson 8.5 shows ceil prevents this in VITS).

**Break cases:**
- utterances with long untranscribed audio (laughs, music) force frames onto neighbouring symbols, inflating their durations;
- transcripts missing a word: the DP must spread that word's frames over neighbours;
- very short utterances with $T<L$ have no valid path;
- a predictor trained on MAS durations inherits any systematic alignment bias.

**Worked Example (2 symbols × 4 frames):**
*Input.* Log-likelihood matrix (rows symbols a, b; columns frames 1–4): a: $[-1,-1,-5,-6]$, b: $[-6,-4,-1,-1]$.

*Steps.*
- Row a: $Q_{a,1}=-1$, $Q_{a,2}=-2$, $Q_{a,3}=-7$, $Q_{a,4}=-13$.
- Row b: $Q_{b,1}=-\infty$; $Q_{b,2}=\max(Q_{a,1},Q_{b,1})-4=-5$; $Q_{b,3}=\max(Q_{a,2},Q_{b,2})-1=-3$; $Q_{b,4}=\max(Q_{a,3},Q_{b,3})-1=-4$.
- Backtrack from $Q_{b,4}=-4$: it came from $Q_{b,3}$, which came from $Q_{a,2}$.

*Result.* Alignment a a b b, durations $[2,2]$, total log-likelihood $-4$. The alternatives a b b b ($-7$) and a a a b ($-8$) are worse (**D**, CLM-010).

*Interpretation and limits.* Real matrices are hundreds by thousands; the DP is the same. The duration targets for this utterance are $\log 2$ for both symbols.

**Knowledge Check:** Why must the MAS result be detached from the gradient? Why can MAS never assign zero frames to a symbol, while FastSpeech 2's inference path can?

**Guided Practice:** (a) Change frame 2 of symbol b to $-0.5$ and rerun the DP. (b) Load a pinned VITS or Matcha checkpoint, run the training forward on 10 utterances, export `attn`, and compare MAS durations with MFA durations for the same audio.

**Feedback Contract:**
- *Expected Evidence*: (a) $Q_{b,2}=-1.5$, $Q_{b,3}=\max(-2,-1.5)-1=-2.5$, $Q_{b,4}=-3.5$; backtrack b←b←b←a: durations $[1,3]$. (b) A per-phoneme table of MAS vs MFA durations with the largest disagreements explained.
- *Common Failure*: backtracking by row maxima instead of following the recurrence.
- *Diagnostic Hint*: a valid alignment's durations sum to $T$ and every duration is at least 1.
- *Concept to Revisit*: Monotonic, non-skipping alignment.

**Learning Outcome:** Run and explain MAS, and relate its alignment to the duration predictor used at inference.

*(Effort: 50m instruction, 25m practice)*

### Lesson 8.5 — VITS: One Model from Phonemes to Waveform

**Engineering Question:**
What does VITS gain by training text-to-waveform end to end, and which inference knobs control length and variation?

**Concepts & Definitions:**

- **VITS:** a conditional VAE whose posterior encodes linear spectrograms into latents $z$; a normalizing flow maps $z$ to a text-conditioned prior; a decoder that is essentially the HiFi-GAN V1 generator turns $z$ into waveform; adversarial and feature-matching losses train the decoder (**O**, CLM-008).
- **Windowed generator training:** the decoder is trained on random latent slices rather than full utterances (**O**, CLM-008). At the pinned commit `segment_size` is 8192 samples (**O**, CLM-009).
- **Stochastic duration predictor (SDP):** a flow-based duration model that samples durations, so the same text can be spoken with different rhythm (**O**, CLM-008).
- **Inference knobs** in `SynthesizerTrn.infer`: `noise_scale` (latent sampling temperature), `noise_scale_w` (SDP noise), `length_scale` (duration multiplier); all default to 1 (**O**, CLM-009).
- **Loss weights** in `ljs_base.json`: `c_mel` 45, `c_kl` 1.0 (**O**, CLM-009). In `train.py` the generator step sums five terms, `loss_gen_all = loss_gen + loss_fm + loss_mel + loss_dur + loss_kl`. The terms are the adversarial loss, feature matching, the mel L1 loss times `c_mel`, the duration loss (`sum(l_length)`), and the KL term times `c_kl`. The discriminator is trained separately on `loss_disc_all` (**O**, CLM-009). The duration predictor and the waveform decoder therefore receive gradient from one summed objective, and the 45x mel weight dominates the reconstruction signal.
- The vocoder boundary: VITS has no separate vocoder, so there is no mel hand-off contract to break; Speech Module 09 covers the HiFi-GAN generator itself (**O**, CLM-030).

**Mechanism Explanation:**

```mermaid
flowchart LR
    PH["phonemes + blanks"] --> TE["text encoder<br/>mu_p, logs_p per symbol"]
    TE --> DP["duration predictor<br/>(stochastic)"]
    DP --> PATH["w_ceil -> hard path"]
    PATH --> PRIOR["expand mu_p, logs_p to frames"]
    PRIOR --> SAMP["z_p = mu_p + eps * exp(logs_p) * noise_scale"]
    SAMP --> FLOW["flow (reverse)"] --> DEC["HiFi-GAN-style decoder"] --> WAV["waveform"]
```
- Legend: mu_p, logs_p: prior mean and log standard deviation; eps: standard Gaussian noise.

At inference (**O**, CLM-009):

```text
w      = exp(logw) * x_mask * length_scale
w_ceil = ceil(w)
y_len  = clamp_min(sum(w_ceil), 1)
z_p    = m_p + randn_like(m_p) * exp(logs_p) * noise_scale
z      = flow(z_p, y_mask, g=g, reverse=True)
```

Two contrasts with Lesson 8.3: VITS scales **before** rounding and rounds **up**, so no symbol can get zero frames and `length_scale` acts proportionally up to the ceiling; and variation comes from sampling ($\epsilon$, SDP noise), not from pitch/energy predictors. Matcha-TTS, which shares the MAS design, computes `w_ceil = torch.ceil(w) * length_scale` — rounding **before** scaling, and its `y_lengths` is the truncated sum (**O**, CLM-012).

**Quantitative Model / Derivation:**

$$
n_k = \left\lceil e^{\ell_k}\, s \right\rceil, \qquad N = \max\!\Big(1, \sum_k n_k\Big), \qquad h = \prod_m u_m, \qquad F_{\text{seg}} = \frac{S}{h}
$$

where:

- $\ell_k$ is the predicted log-duration that `infer` exponentiates (the SDP samples it in reverse with `noise_scale_w`; the deterministic predictor outputs it directly; either way it is $\log w$, not FastSpeech 2's $\log(w+1)$);
- $s$ is `length_scale`; $n_k$ is the frame count for symbol $k$ (blanks included);
- $u_m$ are the decoder's upsampling rates (`[8,8,2,2]`), whose product is the hop $h$;
- $S$ is `segment_size` in samples and $F_{\text{seg}}$ the number of latent frames in one training window.

*Step-by-step.*
1. Ceil guarantees $n_k\ge1$ for any positive prediction.
2. $h=8\cdot8\cdot2\cdot2=256$ matches the 256-sample hop of the spectrogram, so one latent frame becomes exactly 256 samples.
3. $F_{\text{seg}}=8192/256=32$ frames $=0.372$ s at 22,050 Hz: the decoder never sees more than 0.37 s at once during training (**D**, CLM-010).

**Break cases:**
- `noise_scale` too high: unstable, noisy timbre; too low: flat, buzzy output (**H**, CLM-025);
- non-deterministic durations confuse A/B tests unless `noise_scale_w` and seed are fixed;
- a multi-speaker checkpoint called without `sid` falls back to an unconditioned path;
- long-range prosody errors that a 0.37 s decoder window cannot see.

**Worked Example (same predictions, three rounding rules):**
*Input.* $\ell=[2.3,1.1,0.4,3.0]$ as in Lesson 8.3, read as VITS log-durations; $e^{\ell}=[9.974, 3.004, 1.492, 20.086]$.

*Steps.*
- VITS, $s=1$: $\lceil\cdot\rceil = [10,4,2,21]$, $N=37$.
- VITS, $s=1.2$: $\lceil [11.97, 3.60, 1.79, 24.10]\rceil = [12,4,2,25]$, $N=43$, ratio $43/37=1.162$.
- Matcha rule, $s=1.2$: $\lceil e^{\ell}\rceil\cdot1.2 = [12, 4.8, 2.4, 25.2]$, sum $44.4$, `.long()` → $44$ frames, ratio $44/37=1.189$.

*Result.* Same predictions, three different lengths, and no phoneme drops to zero in either MAS-trained model here (**D**, CLM-010). For Matcha this depends on the example: its rounding works on the running total, so six one-frame symbols at scale 0.5 give $[1,0,1,0,1,0]$. VITS rounds each symbol up and never gives zero.

*Interpretation and limits.* Ceil biases durations up by up to one frame each; with blanks the symbol count is $2L+1$, so that bias is up to $2L+1$ frames per utterance at $s=1$ (about half that on average), which a model trained this way has learned to absorb.

Matcha's non-integer `w_ceil` is passed straight into `generate_path`, which builds the path from `sequence_mask(cumsum(w_ceil), t_y)`, where `sequence_mask` is `arange(max_length) < length` (**O**, CLM-012):
- Each fractional cumulative boundary $c_k$ admits $\lceil c_k\rceil$ frames, so symbol $k$ gets $\lceil c_k\rceil - \lceil c_{k-1}\rceil$ frames. Rounding is cumulative, so the error never exceeds one frame and does not accumulate.
- The path is then multiplied by the mask from the truncated `y_lengths`, which cuts frames past $\lfloor\sum\rfloor$.
- For the example at $s=1.2$: cumulative $[12, 16.8, 19.2, 44.4]$ → $\lceil\cdot\rceil = [12,17,20,45]$ → per symbol $[12,5,3,25]$. The mask at 44 frames trims the last symbol to 24, giving $[12,5,3,24]$, 44 frames (**D**, CLM-010).
- At $s=1$ every `w_ceil` is an integer and none of this matters.

**Knowledge Check:** Why does VITS not need a mel-spectrogram contract with a vocoder, and what does it lose in exchange? Which knob changes rhythm but not timbre?

**Guided Practice:** (a) Compute VITS frames for the example at $s=0.8$. (b) With a pinned VITS checkpoint, sweep `noise_scale` in $\{0.3, 0.667, 1.0\}$ and `noise_scale_w` in $\{0, 0.8\}$ with 5 seeds per cell; log length, round-trip WER, and listening notes.

**Feedback Contract:**
- *Expected Evidence*: (a) $\lceil[7.98, 2.40, 1.19, 16.07]\rceil=[8,3,2,17]$, $N=30$. (b) A grid showing length variance driven by `noise_scale_w` and timbre/noise changes driven by `noise_scale`.
- *Common Failure*: attributing rhythm changes to `noise_scale`.
- *Diagnostic Hint*: hold the seed and change one knob; if `y_lengths` changes, it was a duration knob.
- *Concept to Revisit*: Stochastic duration; windowed training.

**Learning Outcome:** Explain the VITS training graph and inference knobs, and predict length and variation changes from them.

*(Effort: 50m instruction, 25m practice)*

### Lesson 8.6 — Flow Matching for Acoustic Models: Matcha-TTS

**Engineering Question:**
What does a flow-matching acoustic model compute per solver step, and what do fewer steps cost?

**Concepts & Definitions:**

- **Conditional flow matching (CFM):** train a network $v_\theta(x_t,t,\text{cond})$ to regress the velocity of a chosen path from noise $x_0$ to data $x_1$. This module uses the conditional optimal-transport path of Lipman et al. §4.1 Example II (**O**, CLM-011), written out in the block below.
- **Matcha-TTS:** a text encoder and MAS-trained duration predictor (as in Lesson 8.4) produce frame-level conditioning $\mu$; an OT-CFM decoder generates the mel from noise with a fixed-step Euler solver (**O**, CLM-012, CLM-013).
- **NFE (number of function evaluations):** how many times the network is called per utterance; the main inference cost of an ODE sampler.
- **Temperature** in Matcha: scales the initial noise, `z = torch.randn_like(mu) * temperature` (**O**, CLM-012).

$$
x_t = \bigl(1-(1-\sigma_{\min})\,t\bigr)\,x_0 + t\,x_1, \qquad u_t = x_1 - (1-\sigma_{\min})\,x_0, \qquad
\mathcal L = \mathbb E_{t,x_0,x_1}\big\|v_\theta(x_t,t,\mu) - u_t\big\|^2
$$

where:

- $t\in[0,1]$ is path time (noise at 0, data at 1), sampled uniformly in training;
- $x_0\sim\mathcal N(0,I)$ has the shape of the mel matrix; $x_1$ is the target mel;
- $\sigma_{\min}$ keeps a little noise at $t=1$; Matcha's default is $10^{-4}$ (**O**, CLM-012);
- $u_t$ is the path's velocity $dx_t/dt$ and $\mathcal L$ the regression loss (Matcha's `compute_loss` computes `y = (1 - (1 - self.sigma_min) * t) * z + t * x1`, `u = x1 - (1 - self.sigma_min) * z`, then MSE);
- $\mu$ is the duration-expanded encoder output.

*Step-by-step.*
1. $\frac{d}{dt}x_t = -(1-\sigma_{\min})x_0 + x_1 = u_t$: the velocity is constant along each path.
2. Sampling integrates $dx/dt = v_\theta$ from $t=0$ to $1$. Matcha uses `t_span = torch.linspace(0, 1, n_timesteps + 1)` and `x = x + dt * dphi_dt`: $N$ uniform Euler steps, $N$ network calls (**O**, CLM-012).
3. Each call processes the whole utterance; step count does not grow with duration, but per-step cost does.
4. If every path were known, Euler would be exact in one step. The network sees only $x_t$, so where several targets are plausible it predicts their average velocity (**D**, CLM-017).

**Mechanism Explanation:**

Length and alignment are decided before the flow runs (duration predictor + hard path), so the flow cannot skip or repeat words. The step count trades latency against how far trajectories commit to one mode. Matcha's Table 1 (LJ Speech, RTF including vocoding, authors' hardware) reports (**O**, CLM-013, author-reported):

| config | params | RTF | WER (%) | MOS |
|---|---|---|---|---|
| MAT-2 (2 steps) | 18.2M | 0.015 | 2.34 | 3.65 |
| MAT-4 | 18.2M | 0.019 | 2.15 | 3.77 |
| MAT-10 | 18.2M | 0.038 | 2.09 | 3.84 |
| VITS | 36.3M | 0.074 | 2.52 | 3.71 |
| FastSpeech 2 | 41.2M | 0.010 | 4.18 | 3.29 |

Read this as one lab's evidence on one corpus and vocoder: fewer steps lowered MOS and slightly raised WER; FastSpeech 2 was fastest but least intelligible in their setup.

**Quantitative Model / Derivation:**

Compute per utterance for a fixed-step ODE sampler:

$$
\text{NFE} = N \cdot g, \qquad t_{\text{gen}} \approx \text{RTF} \cdot D
$$

where:

- $N$ is the number of solver steps; $g$ is network predictions per step (1 without classifier-free guidance, 2 with it, Lesson 8.7);
- RTF is measured compute time divided by audio duration $D$ (in seconds), on stated hardware;
- $t_{\text{gen}}$ is the expected compute time for an utterance of duration $D$.

*Step-by-step.* Matcha's decoder makes one estimator call per Euler step and no guidance call, so $g=1$ and MAT-4 costs 4 NFE (**D**, CLM-017). At RTF 0.019, a 10 s utterance costs about $0.19$ s of compute on the authors' hardware; MAT-10 at 0.038 costs $0.38$ s.

**Worked Example (why one step averages):**
*Input.* A 1-D toy: target $x_1\in\{-1,+1\}$ with equal probability, $\sigma_{\min}=0$, sampler starting at $x_0=0$.

*Steps.*
- At $t=0$, $x_t=0$ for either target.
- The ideal velocity is $E[x_1-x_0\mid x_t=0] = 0.5(-1)+0.5(+1)-0 = 0$.
- One Euler step: $x = 0 + 1\times0 = 0$, which is neither target.
- From a random $x_0=0.1$, the conditional expectation tilts toward $+1$ as $t$ grows, so several small steps commit to a mode instead of the mean.

*Result.* The step count buys mode commitment. In TTS this appears as flat prosody or muffled detail at very low step counts (**H**, CLM-025).

*Interpretation and limits.* Real models learn curved effective flows; distillation (Lesson 8.7) trains networks that take large steps without averaging.

**Knowledge Check:** Why can a Matcha-style model not skip a word even at 1 step, while it can still sound flat? Why is comparing models by step count insufficient?

**Guided Practice:** (a) Using the table, compute compute-time for 30 s of audio for MAT-2, MAT-10, and VITS. (b) With a pinned Matcha checkpoint, sweep $N\in\{1,2,4,10,32\}$ at fixed seed and temperature; record wall time, round-trip WER, and listening notes.

**Feedback Contract:**
- *Expected Evidence*: (a) $0.45$ s, $1.14$ s, $2.22$ s on the authors' hardware. (b) Time roughly linear in $N$; WER stabilizing after a few steps; notes changing mainly at the lowest $N$.
- *Common Failure*: changing solver, temperature, and step count together.
- *Diagnostic Hint*: fix seed and temperature; differences then come from $N$ alone.
- *Concept to Revisit*: CFM path; NFE.

**Learning Outcome:** Derive the CFM objective and sampler, count NFE, and choose a step count from measured latency and quality.

*(Effort: 55m instruction, 25m practice)*

### Lesson 8.7 — F5-TTS: Filler-Token Infilling, Guidance, Sway Sampling, and Few-Step Decoding

**Engineering Question:**
When a model is told only the total length, who decides that length, and what does each sampler setting cost in network calls and in failure risk?

**Concepts & Definitions:**

- **F5-TTS:** a non-autoregressive flow-matching model (DiT backbone) trained to infill masked mel frames given the surrounding audio and the full text. The character sequence is "simply padded with filler tokens to the same length as input speech" and refined by ConvNeXt V2 blocks; there is no duration predictor or phoneme aligner (**O**, CLM-014). This follows E2 TTS and the Voicebox infilling objective (**O**, CLM-018).
- **Training data and features (paper):** about 95K hours of Emilia (English and Chinese) after filtering; 100-dimensional log mel-filterbank at 24 kHz with hop 256; a random 70%–100% of mel frames masked (**O**, CLM-014). The pinned `F5TTS_v1_Base.yaml` uses DiT dim 1024, depth 22, 16 heads, `mel_spec_type: vocos` (**O**, CLM-015).
- **Classifier-free guidance (CFG):** during training, audio and text conditions are dropped at random (`audio_drop_prob` 0.3, `cond_drop_prob` 0.2 at the pin); at inference both a conditional and an unconditional velocity are computed and extrapolated (**O**, CLM-015).
- **Sway Sampling:** a non-uniform time schedule applied at inference (paper Eq. 7) (**O**, CLM-014).
- **EPSS:** Empirically Pruned Step Sampling, a training-free non-uniform schedule for few steps (2025) (**O**, CLM-019). At the pin, `CFM.sample` uses it by default when the step count is in a predefined table (**O**, CLM-015).
- **Total-length rule:** F5's inference utility estimates duration from the ratio of text length to prompt audio length (paper: characters; pinned code: UTF-8 bytes) (**O**, CLM-014, CLM-016).

**Mechanism Explanation:**

```mermaid
sequenceDiagram
    participant U as caller
    participant I as utils_infer
    participant C as CFM.sample
    participant T as DiT transformer
    U->>I: ref_audio, ref_text, gen_text, speed
    I->>I: duration = ref_frames + int(ref_frames / ref_bytes * gen_bytes / local_speed)
    I->>C: cond=prompt mel, text=ref_text+gen_text, duration, steps=32, cfg=2.0, sway=-1.0
    C->>C: t = linspace or EPSS table, then sway warp
    loop each Euler step
        C->>T: x, cond, text, t (cfg_infer=True, batch doubled)
        T-->>C: pred, null_pred
        C->>C: v = pred + (pred - null_pred) * cfg
    end
    C-->>I: out with prompt frames restored
```
- Legend: cond: prompt mel frames; cfg_infer: one forward over a doubled batch that returns conditional and unconditional predictions.

Code facts at the pin (**O**, CLM-015, CLM-016):
- Training path: `φ = (1 - t) * x0 + t * x1`, `flow = x1 - x0` (no $\sigma_{\min}$, unlike Matcha).
- `CFM.sample` signature defaults: `steps=32`, `cfg_strength=1.0`, `sway_sampling_coef=None`, `use_epss=True`. The inference utility overrides with `nfe_step = 32`, `cfg_strength = 2.0`, `sway_sampling_coef = -1.0`, `ode_method = "euler"`.
- Guidance: if `cfg_strength < 1e-5` one plain call; otherwise one transformer call with `cfg_infer=True`, `torch.chunk(pred_cfg, 2, dim=0)`, and `return pred + (pred - null_pred) * cfg_strength`.
- Schedule: `if t_start == 0 and use_epss: t = get_epss_timesteps(steps, ...)` else `linspace(t_start, 1, steps + 1)`; then, if set, `t = t + sway_sampling_coef * (torch.cos(torch.pi / 2 * t) - 1 + t)`. `get_epss_timesteps` has entries only for 5, 6, 7, 10, 12, 16 steps (multiples of $1/32$) and falls back to `linspace` otherwise, so the default 32 steps is uniform before the sway warp.
- Length floor: `duration = max(max(text_len, prompt_len) + 1, duration)`, so generation is never shorter than the text or the prompt plus one frame; output keeps prompt frames via `torch.where(cond_mask, cond, out)`.
- Length rule in `infer_batch_process` of `utils_infer.py` (inner function `_infer_basic`; `infer_process` is the wrapper that calls it): `duration = ref_audio_len + int(ref_audio_len / ref_text_len * gen_text_len / local_speed)` with lengths from `len(x.encode("utf-8"))`, and `if len(gen_text.encode("utf-8")) < 10: local_speed = speed * 0.3`.

**Quantitative Model / Derivation:**

Guided velocity, sway warp, cost, and length:

$$
\tilde v = v_c + w\,(v_c - v_u), \qquad
t' = t + s\Big(\cos\frac{\pi t}{2} - 1 + t\Big), \qquad
\text{NFE} = N\cdot g, \qquad
N_{\text{tot}} = F_r + \Big\lfloor \frac{F_r}{B_r}\cdot\frac{B_g}{\rho} \Big\rfloor
$$

where:

- $v_c$, $v_u$ are the conditional and unconditional velocity predictions; $w$ is `cfg_strength` (2.0 in the inference utility), so $\tilde v = 3v_c - 2v_u$ at the default;
- $t\in[0,1]$ is a uniform (or EPSS) grid point and $s$ is `sway_sampling_coef`; $t'$ is the warped time;
- $N$ is the step count; $g=2$ predictions per step when $w>0$ (computed in one doubled-batch forward, so memory and FLOPs double while the call count does not);
- $F_r$ is the prompt length in mel frames; $B_r$, $B_g$ are the UTF-8 byte lengths of reference and generated text; $\rho$ is `local_speed`; $N_{\text{tot}}$ is total frames including the prompt.

*Step-by-step.*
1. **Guidance.** $w=0$ gives the conditional prediction; $w>0$ pushes away from the unconditional one, strengthening text/prompt adherence at the cost of a second prediction per step.
2. **Sway.** With $s=-1$, $t' = t - (\cos\frac{\pi t}{2} - 1 + t) = 1-\cos\frac{\pi t}{2}$. Near $t=0$ this is about $\frac{\pi^2 t^2}{8}$, so early steps are compressed: the first of 32 steps ends at $t'=0.0012$ instead of $0.031$, and 21 of the 32 grid points fall below $t'=0.5$ (**D**, CLM-017). More steps are spent where the trajectory is chosen (near noise).
3. **EPSS.** For 7 steps the grid is $[0,2,4,6,8,16,24,32]/32$: four small steps up to $t=0.25$, then three large ones (**O**, CLM-015). The EPSS paper reports 7 steps at RTF 0.030 on an RTX 3090, about 4x faster than the original F5-TTS (**O**, CLM-019, author-reported).
4. **Length.** The prompt's bytes-per-frame rate is transferred to the generated text. Byte length is a proxy for spoken length only if both texts have similar bytes per second of speech; one CJK character is 3 bytes, one ASCII letter is 1.

**Break cases:**
- short replies under 10 bytes slowed by a further factor of 0.3 (`local_speed = speed * 0.3` at the pin, so 0.3 at the default `speed=1`), which stretches "Yes.";
- English prompt with Chinese target text, or the reverse, mis-sizing duration by the bytes-per-second ratio;
- prompt text that does not match the prompt audio (wrong transcript) skews $F_r/B_r$;
- prompt content leaking into the output in infilling models (SWivid/F5-TTS issue #85, "Sometimes generates output with a phrase from reference audio", closed; **O**, CLM-028);
- 2-step decoding with guidance on the first step eroding speaker similarity (below).

**Worked Example (F5 length rule and NFE, synthetic inputs, pinned rule):**
*Input.* 24 kHz, hop 256 (93.75 frames/s). Prompt audio 5 s with a 40-byte transcript.

*Steps.*
- $F_r = \lfloor 5\times24{,}000/256\rfloor = \lfloor 468.75\rfloor = 468$ frames.
- Generated text 80 bytes, speed 1: $N_{\text{tot}} = 468 + \lfloor 468/40\times80\rfloor = 468+936 = 1404$ frames $= 14.98$ s (prompt 5 s + about 10 s new).
- Speed 0.5: generated part $\lfloor 468/40\times80/0.5\rfloor = 1872$ frames (20 s).
- "Yes." (4 bytes, below 10) at `speed=1`: $\rho = 1\times0.3 = 0.3$, generated part $\lfloor 11.7\times4/0.3\rfloor = 156$ frames $= 1.66$ s, versus $\lfloor 11.7\times 4\rfloor = 46$ frames $= 0.49$ s without the override.
- NFE: default 32 steps × 2 = 64 predictions; EPSS 7 steps × 2 = 14; Matcha MAT-4 = 4.

*Result.* The duration is fixed before the first network call, by a byte ratio; a short reply is generated 3.4x longer than the proportional rule would give (**D**, CLM-017). Guidance doubles per-step work.

*Interpretation and limits.* Whether 1.66 s for "Yes." sounds natural depends on the model filling the time with silence or slow speech; measure it (LAB E). The authors report RTF 0.15 for F5-TTS (**O**, CLM-014), on hardware and settings that must be read from the paper before comparing.

**Few-step frontier (2025–2026, abstract-level, author-reported):**
- ZipVoice: 100k hours, flow distillation that removes the CFG cost, average upsampling as the initial text–speech alignment; reported 3 times smaller and up to 30 times faster than a DiT flow-matching baseline (**O**, CLM-020).
- IntMeanFlow: integral-velocity (MeanFlow) distillation; 1-NFE token-to-spectrogram and 3-NFE text-to-spectrogram generation (**O**, CLM-021).
- Lee et al. (Nov 2026): in few-step token-conditioned flow-matching TTS, 2-step decoding leaves WER unchanged but lowers speaker similarity by 1–6 points versus the official 10+ step setting; applying no guidance on the first (pure-noise) step recovers 84–91% of the loss on CosyVoice 2/3 at 3 NFE (**O**, CLM-022). This makes "WER unchanged" insufficient evidence for cutting steps.

**Knowledge Check:** Which F5 setting changes cost without changing the network: `nfe_step`, `cfg_strength`, or `sway_sampling_coef`? Why does the EPSS branch not affect the default 32-step run?

**Guided Practice:** (a) Prompt 6 s with a 30-byte transcript; target text is 12 Chinese characters (36 bytes). Compute $F_r$ and the generated frames. (b) Run a pinned F5-TTS checkpoint at NFE $\in\{7,16,32\}$ × CFG $\in\{0,2\}$ × sway $\in\{\text{None},-1\}$ with a fixed seed; record wall time, round-trip WER, and speaker similarity.

**Feedback Contract:**
- *Expected Evidence*: (a) $F_r=\lfloor 6\times93.75\rfloor = 562$; generated $\lfloor 562/30\times36\rfloor = 674$ frames $= 7.19$ s for 12 characters, i.e. the English prompt's byte rate assigns 0.6 s per Chinese character. (b) A table where wall time tracks NFE × $g$, and where similarity (not only WER) is compared across low-NFE cells.
- *Common Failure*: treating `nfe_step` as total network work while CFG doubles it; trusting the paper's "characters" when the code counts bytes.
- *Diagnostic Hint*: log `duration`, $B_r$, $B_g$, and `local_speed` per request; a length bug is visible before any audio.
- *Concept to Revisit*: Total-length rule; CFG cost; sway warp.

**Learning Outcome:** Reproduce F5-TTS's length and schedule decisions from code, account for NFE under guidance, and evaluate few-step settings on intelligibility and similarity together.

*(Effort: 65m instruction, 30m practice)*

## 05 Literature & Production Source Map

**Evidence status:** paper items below were read in full text (ar5iv HTML, sections named) or at abstract level, as the registry records per claim. Venues were checked on 2026-12-01 from the arXiv Comments field or the ACL Anthology (CLM-031); items with no venue listed are given with their arXiv date.

**REFERENCE / BASELINE**

- [Natural TTS Synthesis by Conditioning WaveNet on Mel Spectrogram Predictions](https://arxiv.org/abs/1712.05884) (Tacotron 2) — Shen et al., ICASSP 2018 (arXiv Dec 2017). Reading pointers: §2.2 spectrogram prediction network (framing, location-sensitive attention, stop token); Table 1 MOS, author-reported (CLM-001).
- [FastSpeech 2](https://arxiv.org/abs/2006.04558) — Ren et al., ICLR 2021 (arXiv Jun 2020). Reading pointers: abstract (3x training speed-up), §3 MFA durations, energy definition, pitch in the CWT domain (CLM-004). Predecessor: [FastSpeech](https://arxiv.org/abs/1905.09263) — Ren et al. (2019), length regulator with teacher durations.
- [Glow-TTS](https://arxiv.org/abs/2005.11129) — Kim et al. (arXiv May 2020). Reading pointer: monotonic alignment search (CLM-007).
- [VITS](https://arxiv.org/abs/2106.06103) — Kim et al., ICML 2021 (arXiv Jun 2021). Reading pointers: §2.1.2 windowed generator training, §2.2.1 MAS, §2.5.5 stochastic duration predictor (CLM-008).
- [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747) — Lipman et al. (arXiv Oct 2022). Reading pointer: §4.1 Example II, conditional OT path (CLM-011).
- [HiFi-GAN](https://arxiv.org/abs/2010.05646) — Kong et al. (arXiv Oct 2020). Only as the downstream vocoder contract here; taught in Speech Module 09 (CLM-030).

**FLOW-MATCHING TTS**

- [Matcha-TTS](https://arxiv.org/abs/2309.03199) — Mehta et al., ICASSP 2024 (arXiv Sep 2023). Reading pointer: Table 1 (LJ Speech; RTF includes vocoding) (CLM-013).
- [Voicebox](https://arxiv.org/abs/2306.15687) — Le et al. (arXiv Jun 2023) and [E2 TTS](https://arxiv.org/abs/2406.18009) — Eskimez et al. (arXiv Jun 2024): masked-infilling flow matching; filler-token text padding (CLM-018).
- [F5-TTS](https://arxiv.org/abs/2410.06885) — Chen et al., ACL 2025 long papers (arXiv Oct 2024). Reading pointers: §3.1 (filler tokens, duration from character ratio), Sway Sampling Eq. 7, data and feature setup; abstract RTF 0.15 (CLM-014).

**CURRENT DEFAULT** (the module's recommended baseline, derived from CLM-005, CLM-012, CLM-015, CLM-016, CLM-017; not an adoption survey): a logged, versioned front-end whose symbols match training; a non-autoregressive acoustic model with an inspectable length decision (explicit durations or a logged total-length rule); a flow-matching decoder whose step count, guidance, and schedule are chosen from measured latency, round-trip WER, and speaker similarity together; a length sanity check (frames per symbol) on every request.

**WORKLOAD-DEPENDENT:** phoneme vs character input; MAS-trained vs aligner-trained durations; deterministic vs stochastic durations; step count, CFG strength, sway coefficient, EPSS; single-speaker (Matcha/VITS) vs prompt-conditioned infilling (F5-TTS).

**FRONTIER / NEWER WORK (2025–2026; abstract-level; author-reported):**

- [Accelerating Flow-Matching-Based TTS via Empirically Pruned Step Sampling](https://arxiv.org/abs/2505.19931) — Zheng et al. (May 2025). Training-free non-uniform schedule for F5-TTS; 7 steps, RTF 0.030 on an RTX 3090, about 4x faster than the original. Now the default branch of `CFM.sample` for table step counts (CLM-019, CLM-015). Changes Lesson 8.7's CURRENT DEFAULT: low step counts need a non-uniform schedule.
- [ZipVoice](https://arxiv.org/abs/2506.13053) — Zhu et al. (Jun 2025). Flow distillation removes CFG cost; reported 3 times smaller and up to 30 times faster than a DiT baseline (CLM-020).
- [IntMeanFlow](https://arxiv.org/abs/2510.07979) — Wang et al. (Oct 2025). 1-NFE token-to-spectrogram, 3-NFE text-to-spectrogram via integral velocity distillation (CLM-021).
- [Guidance at Pure Noise Erodes Speaker Similarity in Few-Step Token-Conditioned Flow-Matching TTS](https://arxiv.org/abs/2611.11179) — Lee et al. (Nov 2026). 2-step decoding: WER unchanged, similarity down 1–6 points; first-step-unguided sampling recovers 84–91% (CLM-022). Changes Lesson 8.7: evaluate step cuts on similarity, not WER alone.
- [PolyNorm](https://arxiv.org/abs/2511.03080) — Wong et al., EMNLP 2025 Industry Track (arXiv Nov 2025). Few-shot LLM text normalization across eight languages. Table 2: GPT-4o 4.17–7.88% WER vs a rule-based production baseline at 9.72–17.49%; GPT-4o-mini does not beat the baseline on Lithuanian (CLM-023). Changes Lesson 8.1: an LLM normalizer is a measured option, but the gain depends on the model.
- [RNN Approaches to Text Normalization: A Challenge](https://arxiv.org/abs/1611.00068) — Sproat and Jaitly (arXiv Nov 2016). Abstract-level: RNN normalization errors can convey completely the wrong message; an FST-based filter mitigates them (CLM-032).
- Search-seen but not opened, so not cited for any claim: Shallow Flow Matching (2505.12226), F5R-TTS (2504.02407), DriftTTS, a G2P benchmark for user-generated text. `TODO_VERIFY` (CLM-029).

**LEGACY / INSUFFICIENT:** attention-only AR decoding with no length sanity check; raising `max_decoder_steps` as a fix; comparing models by step count rather than NFE × per-call cost; judging few-step settings on WER alone; treating a paper's framing as the repository's; front-end changes without re-validating against the checkpoint's symbol inventory.

**PRODUCTION SOURCE TRACE** (static reading; files re-read 2026-11-30; nothing executed)

- `NVIDIA/tacotron2@185cd24e046cc1304b4f8e564734d2498c6e2e6f`: `hparams.py` (22050 Hz, hop 256, `max_decoder_steps=1000`, `gate_threshold=0.5`); `model.py` `Decoder.inference` (gate break, cap warning), `Prenet.forward` (dropout `training=True`), `attention_weights_cum` (CLM-002).
- `ming024/FastSpeech2@d4e79eb52e8b01d24703b2dfc0385544092958f3`: `model/modules.py` `VarianceAdaptor.forward`, `LengthRegulator.expand`; `model/loss.py` $\log(d+1)$ target (CLM-005).
- `jaywalnut310/vits@2e561ba58618d021b5b8323d3765880f7e0ecfdb`: `models.py` `SynthesizerTrn.forward/infer`; `train.py` generator/discriminator losses; `commons.py` `intersperse`; `configs/ljs_base.json`; `text/cleaners.py` `english_cleaners2` (CLM-009, CLM-024).
- `shivammehta25/Matcha-TTS@bd4d90d93214b37f7a159cf205ae85762c2c10aa`: `matcha/models/components/flow_matching.py` `BASECFM.forward/solve_euler/compute_loss` (inherited by `CFM`); `matcha/models/matcha_tts.py` `synthesise` and MAS training; `matcha/utils/model.py` `generate_path`, `sequence_mask` (CLM-012).
- `SWivid/F5-TTS@e37d1844d5f9d0aa3e8f83bdea4ca84728afe3ac`: `src/f5_tts/model/cfm.py` `CFM.sample/forward`; `src/f5_tts/model/utils.py` `get_epss_timesteps`; `src/f5_tts/infer/utils_infer.py` module defaults and the length rule in `infer_batch_process` → `_infer_basic` (CLM-016); `src/f5_tts/configs/F5TTS_v1_Base.yaml` (CLM-015, CLM-016).
- Scope: these are reference implementations at one commit, not definitions of the methods. Forks and later releases may change defaults.

### LAYER 2: ENGINEERING PRACTICE LAYER

## 06 Engineering Labs

All labs follow `PREDICT → BUILD → MEASURE → EXPLAIN → BREAK → IMPROVE → FALSIFY`. Every run logs model commit and checkpoint, front-end versions, sampler settings, seed, vocoder, and hardware.

### LAB A — Front-End Contract Audit

- **Hardware:** CPU.
- **Objective:** build a front-end test suite that catches normalization, G2P, and symbol-contract errors before audio exists.
- **Pre-Registered Hypothesis:** on a 200-sentence set rich in numerals, units, names, and URLs, most content errors in a non-AR model's output are already visible in the normalized or phoneme string (**H**, CLM-027).
- **Independent Variables:** normalizer (rule-based vs LLM-assisted), eSpeak version, `convert_to_ascii` on/off, punctuation policy.
- **Dependent Variables:** error rate per category in normalized text and phoneme strings; symbol-inventory mismatches against the checkpoint's training filelist; share of later round-trip-WER errors traceable to the front-end.
- **Break & Falsify:** upgrade eSpeak; feed accented and non-Latin names; strip punctuation at inference only.
- **Alignment:** Lesson 8.1.
- **Effort Estimate:** 3h.

### LAB B — Attention Decoder Length Failures

- **Hardware:** COLAB-GPU optional; CPU works for short sentences.
- **Objective:** measure how often a pinned Tacotron 2 checkpoint truncates, babbles, skips, or repeats, and build a detector from logs.
- **Pre-Registered Hypothesis:** cap hits and non-diagonal alignments concentrate on long and repetitive inputs (**H**, CLM-026).
- **Independent Variables:** sentence length (2–20 s), repetition, punctuation, `max_decoder_steps`, `gate_threshold`.
- **Dependent Variables:** frames, cap-hit rate, frames per phoneme, alignment diagonality, round-trip WER; same sentences through a duration-based model for comparison.
- **Break & Falsify:** sentences over 11.6 s; "very very very"; a threshold of 0.9.
- **Alignment:** Lesson 8.2 and Incident 08.1.
- **Effort Estimate:** 4h.

### LAB C — Duration Control and MAS by Hand and in Code

- **Hardware:** CPU.
- **Objective:** reproduce FastSpeech 2, VITS, and Matcha length rules and MAS on real predictions, and quantify zero-frame phonemes and control nonlinearity.
- **Pre-Registered Hypothesis:** at non-integer `d_control` the FastSpeech 2 rule never delivers more frames than requested (so it slows speech down too little and speeds it up too much), while VITS's ceil rule never yields zero frames (**D**, CLM-006, CLM-010).
- **Independent Variables:** model, length control value, sentence set.
- **Dependent Variables:** per-phoneme durations, zero-frame count, achieved/requested length ratio, MAS vs MFA duration differences.
- **Break & Falsify:** single-phoneme words; very fast control (0.5); utterances with untranscribed laughter for MAS.
- **Alignment:** Lessons 8.3–8.5.
- **Effort Estimate:** 3h.

### LAB D — Flow-Matching Step, Guidance, and Schedule Sweep

- **Hardware:** COLAB-GPU (or a local GPU).
- **Objective:** map latency, round-trip WER, and speaker similarity over steps × CFG × schedule for Matcha-TTS and F5-TTS.
- **Pre-Registered Hypothesis:** below a few steps, similarity and listening quality degrade before WER does, and first-step guidance accounts for part of the similarity loss (**H**, CLM-025).
- **Independent Variables:** NFE, `cfg_strength`, sway coefficient, EPSS on/off, first-step guidance on/off, seed.
- **Dependent Variables:** wall time and peak memory per utterance, NFE × $g$, round-trip WER, speaker similarity (F5), listening notes; paired by sentence and seed.
- **Break & Falsify:** NFE 2 with CFG 2; a step count not in the EPSS table; sway on top of EPSS.
- **Alignment:** Lessons 8.6–8.7.
- **Effort Estimate:** 4.5h.

### LAB E — Total-Length Rule Under Short and Mixed-Script Text

- **Hardware:** COLAB-GPU.
- **Objective:** measure how F5-TTS's byte-ratio duration rule behaves on short replies and on prompt/target language mismatches, and test a fix.
- **Pre-Registered Hypothesis:** requests under 10 bytes and cross-script prompt/target pairs show the largest deviations between generated and natural speaking rate.
- **Independent Variables:** target byte length, prompt language vs target language, `speed`, `fix_duration`, an alternative length rule (e.g. phoneme count or a small duration predictor).
- **Dependent Variables:** requested frames, trailing silence, syllables per second, round-trip WER, prompt-leakage rate (ASR of output overlapping prompt text).
- **Break & Falsify:** "Yes.", "OK", a 3-character Chinese reply under an English prompt, a wrong prompt transcript.
- **Alignment:** Lesson 8.7 and Incident 08.1.
- **Effort Estimate:** 3.5h.

**Runnable arithmetic check (CPU, synthetic; not a quality experiment):**
```python
import math

# Lesson 8.1 / 8.2: frame rates, frame budget, Tacotron 2 cap
assert math.isclose(22050 / 256, 86.1328125)
assert math.ceil(10 * 22050 / 256) == 862
assert 2 * 120 + 1 == 241
assert math.isclose(862 / 120, 7.183333, rel_tol=1e-6)
assert 24000 * 0.0125 == 300 and 24000 / 300 == 80
assert math.isclose(1000 * 256 / 22050, 11.609977, rel_tol=1e-6)
assert math.ceil(15 * 22050 / 256) == 1292 and math.isclose(292 * 256 / 22050, 3.39, abs_tol=0.01)
assert math.ceil(6 * 22050 / 256) == 517
def intersperse(lst, item):  # vits commons.intersperse
    result = [item] * (len(lst) * 2 + 1)
    result[1::2] = lst
    return result
assert intersperse([5, 6, 7], 0) == [0, 5, 0, 6, 0, 7, 0]

# Lesson 8.3: FastSpeech 2 duration rule (round, then scale, then int())
ld = [2.3, 1.1, 0.4, 3.0]
r = [round(math.exp(d) - 1) for d in ld]
assert r == [9, 2, 0, 19] and sum(r) == 30
fs2 = lambda c: [int(max(0.0, x * c)) for x in r]
assert fs2(1.2) == [10, 2, 0, 22] and sum(fs2(1.2)) == 34
assert fs2(0.8) == [7, 1, 0, 15] and sum(fs2(0.8)) == 23
assert math.isclose(30 / 86.1328125, 0.348, abs_tol=1e-3)

# Lesson 8.4: MAS dynamic program
def mas(L):
    n, T = len(L), len(L[0]); NEG = float("-inf")
    Q = [[NEG] * T for _ in range(n)]
    for j in range(T):
        for i in range(min(j + 1, n)):
            prev = 0.0 if (i == 0 and j == 0) else max(Q[i - 1][j - 1] if i > 0 and j > 0 else NEG, Q[i][j - 1] if j > 0 else NEG)
            Q[i][j] = prev + L[i][j]
    i, dur = n - 1, [0] * n
    for j in range(T - 1, -1, -1):
        dur[i] += 1
        if j > 0 and i > 0 and (i == j or Q[i - 1][j - 1] >= Q[i][j - 1]):
            i -= 1
    return Q[n - 1][T - 1], dur
assert mas([[-1, -1, -5, -6], [-6, -4, -1, -1]]) == (-4, [2, 2])
assert mas([[-1, -1, -5, -6], [-6, -0.5, -1, -1]]) == (-3.5, [1, 3])

# Lesson 8.5: VITS (scale then ceil) vs Matcha (ceil then scale)
w = [math.exp(d) for d in ld]
vits = lambda s: [math.ceil(x * s) for x in w]
assert vits(1.0) == [10, 4, 2, 21] and sum(vits(1.0)) == 37
assert vits(1.2) == [12, 4, 2, 25] and sum(vits(1.2)) == 43
assert vits(0.8) == [8, 3, 2, 17] and sum(vits(0.8)) == 30
assert int(sum(math.ceil(x) * 1.2 for x in w)) == 44
def matcha_path(w_ceil):  # Matcha generate_path: arange(t) < cumsum, then y_mask from truncated total
    T = int(sum(w_ceil)); cum = [sum(w_ceil[:k + 1]) for k in range(len(w_ceil))]
    covered = [sum(1 for f in range(T) if f < c) for c in cum]
    return [b - a for a, b in zip([0] + covered[:-1], covered)]
wc = [math.ceil(x) * 1.2 for x in w]
assert [math.ceil(round(c, 9)) for c in [12, 16.8, 19.2, 44.4]] == [12, 17, 20, 45]
assert matcha_path(wc) == [12, 5, 3, 24] and sum(matcha_path(wc)) == 44
assert 8 * 8 * 2 * 2 == 256 and 8192 // 256 == 32
assert math.isclose(8192 / 22050, 0.3715, abs_tol=1e-4)

# Lesson 8.6: Matcha RTF arithmetic and one-step averaging toy
assert math.isclose(0.019 * 10, 0.19) and math.isclose(0.038 * 10, 0.38)
assert [round(rtf * 30, 2) for rtf in (0.015, 0.038, 0.074)] == [0.45, 1.14, 2.22]
assert 0.5 * (-1) + 0.5 * (+1) - 0 == 0
sigma = 1e-4; x0, x1, t = 0.3, -0.7, 0.4
xt = lambda t: (1 - (1 - sigma) * t) * x0 + t * x1
assert math.isclose((xt(t + 1e-6) - xt(t)) / 1e-6, x1 - (1 - sigma) * x0, rel_tol=1e-6)

# Lesson 8.7: F5-TTS length rule, CFG, sway, EPSS, NFE
assert math.isclose(24000 / 256, 93.75)
Fr = int(5 * 24000 / 256)
assert Fr == 468
f5 = lambda Fr, Br, Bg, rho: Fr + int(Fr / Br * Bg / rho)
assert f5(468, 40, 80, 1.0) == 1404 and math.isclose(1404 * 256 / 24000, 14.976)
assert int(468 / 40 * 80 / 0.5) == 1872
assert int(468 / 40 * 4 / 0.3) == 156 and int(468 / 40 * 4) == 46
assert math.isclose(156 * 256 / 24000, 1.664) and round(156 / 46, 1) == 3.4
assert int(6 * 24000 / 256) == 562 and int(562 / 30 * 36) == 674
assert math.isclose(674 * 256 / 24000, 7.19, abs_tol=0.01)
cfg = lambda vc, vu, wgt: vc + (vc - vu) * wgt
assert math.isclose(cfg(0.5, 0.2, 2.0), 3 * 0.5 - 2 * 0.2)
sway = lambda t, s: t + s * (math.cos(math.pi / 2 * t) - 1 + t)
grid = [sway(k / 32, -1.0) for k in range(33)]
assert all(math.isclose(g, 1 - math.cos(math.pi * (k / 32) / 2), abs_tol=1e-12) for k, g in enumerate(grid))
assert math.isclose(grid[1], 0.0012, abs_tol=1e-4) and sum(1 for g in grid[1:] if g < 0.5) == 21
assert [x / 32 for x in [0, 2, 4, 6, 8, 16, 24, 32]] == [0, 0.0625, 0.125, 0.1875, 0.25, 0.5, 0.75, 1.0]
assert 32 * 2 == 64 and 7 * 2 == 14 and 4 * 1 == 4
assert math.isclose(0.030 * 10, 0.3) and math.isclose(0.15 * 10, 1.5)
print("all module 08 arithmetic checks passed")
```

## 07 Break / Incident Scenarios

### Incident 08.1 — Stretched Short Replies, Rushed Bilingual Answers, and Cut-Off Long Readings

**Incident Symptoms:**
A voice product migrates its default voice from a Tacotron 2 + vocoder stack to an F5-TTS deployment, keeping the old stack as a fallback for long articles. After release: one-word confirmations ("Yes.", "OK") take 1.5–2 s and sound drawn out; Chinese answers under the English brand-voice prompt sound rushed; some long article paragraphs end mid-sentence; round-trip WER on the standard English test set is unchanged, so the release dashboard is green.

**Diagnostic Protocol (Task):**
1. **Form Competing Hypotheses:** the F5 length rule's short-text slowdown (`local_speed = speed * 0.3` under 10 bytes); byte-ratio mis-sizing across scripts; a wrong prompt transcript; the fallback stack's `max_decoder_steps` cap (11.61 s); a front-end change; vocoder mismatch; sampler settings changed in the migration (NFE, CFG, sway).
2. **Identify Missing Evidence:** per-request `duration`, $F_r$, $B_r$, $B_g$, `local_speed`; which stack served each request; output frames vs cap; normalized text and phoneme strings; NFE, `cfg_strength`, schedule; per-language and per-length slices of WER and syllables per second.
3. **Design Discriminating Measurements:** replay the failing requests with `fix_duration` set from a reference speaking rate; replay bilingual answers with a same-language prompt; replay long paragraphs split into sentences on the fallback stack; hold sampler settings fixed while varying only the length input.
4. **Rank Explanations:** short-reply stretching that disappears with `fix_duration` implicates the length rule, not the network; rushed Chinese that disappears with a Chinese prompt implicates the byte ratio; outputs of exactly 1000 frames implicate the cap. Aggregate WER cannot discriminate any of them.
5. **Intervene:** replace the byte-ratio rule with a language-aware rate estimate or a small duration predictor; remove or bound the short-text override; route by script to matching prompts; split long text before the AR fallback and alarm on cap hits.
6. **Remeasure:** per-slice speaking rate, trailing silence, cap-hit rate, round-trip WER, and speaker similarity, before and after, with paired sentences.

Public issue reports match these symptoms (read 2026-12-01; **O**, CLM-028). The mechanisms themselves are verified in code (CLM-002, CLM-016).
- NVIDIA/tacotron2 #418 (open): "Reached max decoder steps" during inference although the alignments look good.
- NVIDIA/tacotron2 #575 (open): the same warning and a noisy tail after a user swapped a speech encoder into Tacotron 2. This is a modified model, not plain text input.
- SWivid/F5-TTS #1331 (closed): "speed argument is silently overridden to 0.3 for any gen_text under 10 bytes". The issue cites v1.1.22 (`84e5a41`). At the pinned `e37d184` the code multiplies instead (`local_speed = speed * 0.3`), so a caller's `speed` still has an effect but short text is always slowed further.
- SWivid/F5-TTS #85 (closed): output sometimes contains a phrase from the reference audio.
- Front-end failures appear in other trackers: jaywalnut310/vits #85 (open) on mispronounced words, Matcha-TTS #162 (open) on replacing eSpeak processing, and Matcha-TTS #175 (open) on an eSpeak wrapper that creates a temp folder per call until file descriptors run out.

### LAYER 3: MASTERY / ASSESSMENT LAYER

## 08 Mastery Assessment

### Enterprise Transfer Problem — A Bilingual Support Voice with Short Replies and Long Readings

Design the acoustic-model layer for a support assistant that speaks English and Chinese, answers with one-word confirmations and with multi-paragraph policy readings, must keep a brand voice, and has a 300 ms compute budget per second of audio on one GPU.

**Required Deliverables:**
1. a front-end specification: normalizer, G2P or character input, symbol inventory, version pins, and a 200-sentence regression suite (LAB A);
2. a length-decision design: which model family decides length, how, with the hand-computed frame count for three requests (one under 10 bytes, one cross-script, one longer than 11.6 s);
3. a comparison of at least two acoustic models (e.g. Matcha-TTS or VITS vs F5-TTS) on round-trip WER, speaker similarity, speaking rate, and RTF, paired by sentence;
4. a sampler setting (NFE, CFG, schedule) defended with LAB D evidence including similarity, not WER alone;
5. an NFE × per-call cost budget that meets the 300 ms/s target with stated hardware;
6. telemetry: per-request frames, frames per symbol, length-rule inputs, cap hits, sampler settings, model commit;
7. a pinned source trace of the chosen model's length and sampler code;
8. an incident diagnosis following Incident 08.1.

## 09 Required Evidence & Rubric

### Required Artifact: Acoustic-Model Length and Cost Report

Submit front-end logs and test results, length-rule traces with hand-checked frame counts, paired model comparisons by slice, the step/guidance/schedule sweep, the cost budget, the source trace with commits, and the incident write-up.

### Rubric Dimensions

- **Mechanism:** *Insufficient* says "the model generates speech." *Competent* names how each family decides length and alignment. *Strong* traces each decision to code at a commit and predicts its failure.
- **Mathematics:** *Insufficient* quotes formulas. *Competent* computes durations, MAS, CFM path, and NFE correctly. *Strong* derives rounding bias, sway warping, and length-rule sensitivity and checks them against logged outputs.
- **Evaluation:** *Insufficient* listens to a few samples. *Competent* reports round-trip WER and similarity per slice. *Strong* pairs by sentence and seed, separates front-end from acoustic errors, and shows where WER hides a regression.
- **Performance:** *Insufficient* compares step counts. *Competent* reports RTF on stated hardware. *Strong* accounts for NFE × guidance × sequence length and memory.
- **Diagnosis:** *Insufficient* retrains. *Competent* isolates the length decision. *Strong* discriminates competing causes with one-factor replays.
- **Operations:** *Insufficient* ships defaults. *Competent* pins front-end and model versions. *Strong* alarms on frames per symbol and cap hits and routes by script.

## 10 Capability Traceability Matrix

| Capability | Taught | Practiced | Assessed | Evidence (artifact reviewers open) |
|---|---|---|---|---|
| Front-end contract | 8.1 | 8.1 Guided Practice; LAB A | Deliverables 1, 6 | LAB A suite with normalized/phoneme strings and symbol-inventory check |
| Attention AR length behavior | 8.2 | 8.2 Guided Practice; LAB B | Deliverable 2; Incident 08.1 steps 1, 4 | LAB B cap-hit and alignment table |
| Explicit duration control | 8.3 | 8.3 Guided Practice; LAB C | Deliverable 2 | LAB C per-phoneme durations and achieved/requested ratios |
| Monotonic alignment search | 8.4 | 8.4 Guided Practice; LAB C | Deliverable 7 | LAB C MAS vs MFA table and DP trace |
| VITS inference knobs | 8.5 | 8.5 Guided Practice; LAB C | Deliverable 3 | LAB C length grid; noise-scale sweep |
| Flow-matching sampling and NFE | 8.6, 8.7 | 8.6/8.7 Guided Practice; LAB D | Deliverables 4, 5 | LAB D sweep with NFE × g, WER, similarity |
| Total-length rule | 8.7 | 8.7 Guided Practice; LAB E | Deliverable 2; Incident 08.1 steps 2–5 | LAB E length-rule replay table |
| Pinned source trace | 8.2–8.7; §05 source trace | LAB B–E code reading | Deliverable 7 | Trace of the length and sampler code at the pinned commits |

## 11 Exit Criteria & Module Wrap-Up

### Exit Criteria

A learner passes when they can: log and audit a front-end against a checkpoint's symbol inventory; predict Tacotron 2 truncation and runaway from its stop rule and cap; compute FastSpeech 2, VITS, and Matcha frame counts from code; run MAS by hand; derive the CFM path and Euler sampler; count NFE under guidance; reproduce F5-TTS's length rule and schedule; and defend a model and sampler setting with paired WER, similarity, and latency evidence.

### Module Wrap-Up (Final Mental Model Reconstruction)

Every acoustic model answers "how many frames, and which frames belong to which symbol" before or while it answers "what do they sound like". Attention decoders answer it implicitly and can fail to stop; duration models answer it explicitly and can round phonemes away; MAS learns the answer from likelihood; filler-token flow models delegate it to a length rule outside the network. Log that decision, check it against the text, and only then tune steps and guidance.

### Cost & Telemetry Hook

- [Lesson 22.1](../../advanced-ai-engineering/22-ai-economics/README.md): cost per generated audio second, split into front-end, acoustic model (NFE × per-call cost), and vocoder, including retries after failed length checks.
- [Lesson 23.1](../../advanced-ai-engineering/23-observability-reliability/README.md): emit normalized text, symbol count, requested and produced frames, frames per symbol, length-rule inputs, cap hits, NFE, CFG, schedule, and model commit per request, so Incident 08.1 is visible in telemetry.

## 12 Competency Targets

```yaml
competency:
  sfia: 5
  bloom: Analyze -> Evaluate
  solo: Relational -> Extended Abstract
  dreyfus: Competent
```
