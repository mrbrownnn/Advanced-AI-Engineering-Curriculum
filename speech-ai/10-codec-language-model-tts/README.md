# Speech Module 10 — Codec Language Model TTS

## 00 Why This Module Exists

A codec language model does not "speak." It predicts discrete tokens of a neural audio codec, one decision at a time, and a decoder turns those tokens into a waveform.
- Every quality, latency and safety property of the voice follows from three choices: which tokens, in what order, and how they are sampled.
- The same failure (a repeated phrase, a skipped word, ten seconds of babble) can come from the prompt, the sampler, the stop decision, the token rate or the serving path.

```mermaid
flowchart LR
    T["text -> phonemes / BPE"] --> LM["codec LM<br/>(AR over time)"]
    P["enrolled voice prompt<br/>(codec tokens)"] --> LM
    LM --> NAR["remaining codebooks<br/>or token-to-mel model"]
    NAR --> DEC["codec decoder / vocoder"] --> W["waveform + watermark"]
```
- Legend: AR: autoregressive (one step per token); NAR: non-autoregressive (one pass per codebook or per chunk).

*Notation note.*
- $T$ is the number of codec frames to generate; $T'$ is the prompt length in frames; $Q$ is the number of RVQ codebooks; $V$ is a codebook (vocabulary) size; $r$ is a token or frame rate in Hz.
- $K$ is overloaded in the sources: in VALL-E 2 it is the repetition **window size**; in the CosyVoice 2 FSQ equation it is the **level bound** $[-K, K]$. This module writes $K_{\text{win}}$ for the window and $K_{\text{fsq}}$ for the level bound.
- $G$ is the VALL-E 2 group size (codes predicted per AR step).

This module covers codec-LM TTS as one knowledge type: the VALL-E AR/NAR factorisation, zero-shot prompting, decoding stability (repetition-aware sampling and length guards), token-rate levers, the CosyVoice semantic-token LM plus flow-matching design, and the consent and watermarking layer that cloning requires.
- Codec internals (EnCodec, DAC, Mimi, RVQ/FSQ training, bitrate design) belong to Speech Module 04.
- Duration-explicit and flow-matching acoustic models (FastSpeech 2, VITS, Matcha-TTS, F5-TTS) belong to Speech Module 08; this module only uses flow matching as CosyVoice's token-to-mel stage.
- Vocoders and mel inversion belong to Speech Module 09.
- Streaming schedulers, jitter buffers and capacity belong to Speech Module 11; full evaluation methodology (MOS, UTMOS, confidence intervals) to Speech Module 12; voice agents to Speech Module 13.

**Research cutoff:** 2026-11-29.
- Paper tables (VALL-E Tables 2-3, VALL-E 2 Table 1, CosyVoice 2 Table 4, AudioSeal Tables 3-4) and the pinned CosyVoice and lifeiteng/vall-e files were re-read on 2026-11-30; the CosyVoice wrapper method, the CosyVoice 2 FSQ shape, VibeVoice's frame rate and the cited GitHub issues were checked on 2026-12-01.
- Items not confirmed are marked `TODO_VERIFY` and carry no required outcome.

**Module Orientation**

- **Engineering problem:** ship a cloned or zero-shot voice whose content errors, length errors and identity drift are bounded and measured, whose latency is planned from token counts, and whose outputs are consented and detectable.
- **What you will do:** count passes and context for a codec LM;
  - trace an AR decoding loop and its stop conditions at a pinned commit;
  - reproduce repetition-aware sampling and compare paper and code;
  - compare token rates and tokenizers;
  - evaluate cloning against prompt length with fixed metric pipelines;
  - embed and attack a watermark;
  - and diagnose a repetition regression caused by a serving-path change.
- **Environment:** Python 3.10+ for arithmetic and analysis; one open codec-LM TTS (CosyVoice 2 or 3 recommended) with a GPU or Colab for synthesis labs; a fixed ASR model and speaker-verification model for round-trip WER and SIM; `audioseal` for LAB D. Record model checkpoint, commit, decoding config, seed and serving path for every run.
- **Evidence rule:** separate source observations (**O**), derivations (**D**), and telemetry-dependent hypotheses (**H**). Paper numbers are author-reported and scoped to that paper's model, data, ASR and speaker-verification pipeline.
- **If You Only Have One Week**: Lessons 10.1, 10.3 and 10.6 — the token-count model, the decoding failure and its guards, and consent plus watermarking. Prompting, token rates and the CosyVoice design build on those.

## 01 Baseline Assumptions

- Speech Module 04: neural codecs, RVQ, frame rate, codebook size and the bitrate identity.
- Speech Module 08: text front end, durations, flow-matching acoustic models.
- Speech Module 09: vocoders and real-time factor.
- Core LLM background: decoder-only Transformers, KV cache, temperature, top-k and nucleus (top-p) sampling.
- Mathematical prerequisites: products of conditional probabilities, logarithms base 2, indicator functions, simple probability.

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
  security: REQUIRED
  economics: SELECTIVE
  architecture_tradeoff: REQUIRED
  research_connection: SELECTIVE

estimated_effort:
  instruction: 6h
  guided_practice: 3.5h
  labs: 16h
  assessment: 3h
  source_trace: 2h
  total: 30.5h
```

Lesson instruction totals 360m; guided practice totals 210m. LABs A–D total 16h (3.5h + 4h + 4.5h + 4h). Source trace covers lifeiteng/vall-e, CosyVoice and AudioSeal, counted once.

The learner must be able to derive a codec LM's sequential cost from its token contract, explain and bound its decoding failures, evaluate zero-shot cloning with controlled metric pipelines, justify a tokenizer and token rate, and defend a consent and watermark design with a stated threat model.

### LAYER 1: KNOWLEDGE / INSTRUCTIONAL LAYER

## 03 Knowledge Map

```mermaid
flowchart TD
    TOK["<b>Token contract</b><br/>rate r, codebooks Q, size V"]
    FACT["<b>Factorisation</b><br/>AR codebook 1 + NAR 2..Q<br/>or single-stream LM"]
    PR["<b>Prompt</b><br/>enrolled codes + transcript"]
    DEC["<b>Decoding</b><br/>sampling, RAS, length guards"]
    RATE["<b>Token-rate levers</b><br/>grouping, 25 Hz semantic tokens"]
    TWO["<b>Two-stage design</b><br/>LM tokens -> flow matching -> vocoder"]
    SAFE["<b>Consent + watermark</b>"]
    OUT["waveform with measured WER, SIM, length, provenance"]

    TOK --> FACT
    PR --> FACT
    FACT --> DEC
    TOK --> RATE --> FACT
    FACT --> TWO --> OUT
    DEC --> OUT
    SAFE --> OUT
```
- Legend: RAS: repetition-aware sampling; WER: word error rate from an ASR round trip; SIM: speaker-embedding cosine similarity.

Keep three loss boundaries separate:

1. **Token/tokenizer loss:** what the codec or tokenizer cannot represent (measure by resynthesis of ground-truth tokens).
2. **Generation loss:** what the LM gets wrong given perfect tokens (content errors, length, identity drift).
3. **Serving loss:** what the deployed path changes (decoding config, engine, chunking, watermark edits).

The resynthesis row ("GroundTruth -> Codec") in VALL-E 2 Table 1 is boundary 1 made visible: SIM 0.905 for ground truth versus 0.823 after the codec round trip under the 3 s prefix protocol (**O**, CLM-007).

## 04 Lessons

### Lesson 10.1 — The Codec Token Grid and the VALL-E AR/NAR Factorisation

**Engineering Question:**
How many sequential model passes does a codec LM need for one utterance, and which part of the token grid sets that number?

**Concepts & Definitions:**

- **Codec token grid:** a neural codec turns $D$ seconds of audio into a $T \times Q$ matrix of integers, with $T = D \cdot r$ frames and $Q$ RVQ codebooks; codebook 1 carries the coarsest information and later codebooks refine the residual (Speech Module 04).
- **VALL-E's grid:** EnCodec on 24 kHz audio at $r = 75$ Hz (a 320-fold reduction) with 8 hierarchical quantizers, i.e. EnCodec at 6 kbps; "given a 10-second waveform, the discrete representation is a matrix with 750 × 8 entries" (**O**, CLM-001).
- **AR stage:** a decoder-only Transformer that generates codebook-1 tokens one frame at a time, conditioned on phonemes and the prompt's codebook-1 tokens as prefix (**O**, CLM-002).
- **NAR stage:** a Transformer that generates the whole column of codebook $j$ in one pass, for $j = 2..8$. During training a stage $i \in [2, 8]$ is sampled at random each step; the input embeds codes of stages $1..i-1$ and **sums** them per frame (Eq. 4-5), and the acoustic prompt for the NAR model is the sum of the embeddings of all eight prompt codebooks (**O**, CLM-002).
- **EOS token:** an extra vocabulary item that ends the AR stage. Duration is not predicted separately: when to stop is one more sampled decision.

$$
p(C \mid x, \tilde C) = \prod_{t=1}^{T} p\!\left(c_{t,1} \mid c_{<t,1}, \tilde c_{:,1}, x\right) \cdot \prod_{j=2}^{Q} p\!\left(c_{:,j} \mid c_{:,<j}, \tilde C, x\right)
$$

where:

- $C$ is the $T \times Q$ matrix of codec tokens to generate; $c_{t,j}$ is the token at frame $t$ in codebook $j$ and $c_{:,j}$ the whole column $j$;
- $x$ is the phoneme sequence (prompt transcript followed by target text);
- $\tilde C$ is the $T' \times Q$ code matrix of the enrolled recording; $\tilde c_{:,1}$ is its first column;
- $T$ is the number of target frames and $Q = 8$ the number of codebooks.

*Step-by-step reading.*

1. The first product has $T$ factors, each conditioned on all earlier codebook-1 tokens: $T$ sequential forward passes, plus one more step whose sampled token is EOS.
2. The AR stage sees only the prompt's first column; the NAR stage sees all $Q$ prompt columns, summed per frame into one embedding (**O**, CLM-002).
3. The second product has $Q - 1$ factors, each producing a whole column in one pass: $Q - 1$ further passes, independent of $T$.
4. Total sequential passes: $(T + 1) + (Q - 1)$, counting the EOS step. A flat AR model over all $T \cdot Q$ tokens would need $T \cdot Q$ (+1).
5. Context at the last AR step is $T' + T$ audio positions plus the phoneme sequence, so per-step cost grows during generation even with a KV cache (attention reads the whole cache).

**Mechanism Explanation:**

The split puts the hard, sequential decision (what content and timing comes next) on the low-rate coarse stream, and the easy, parallel decision (fine acoustic detail given coarse codes) on a few NAR passes.
- The NAR model is decoded greedily and the AR model by sampling (**O**, CLM-003).
- Because the AR stage alone decides length, alignment errors and length errors come from the same place (Lesson 10.3).

*Code trace (unofficial reimplementation).* Microsoft did not release VALL-E code. `lifeiteng/vall-e` is an **unofficial** reimplementation; at commit `9c69096d603ce13174fb5cb025f185e2e9b36ac7` (**O**, CLM-013):
- `valle/models/macros.py`: `NUM_AUDIO_TOKENS = 1024  # EnCodec RVQ bins`, `NUM_TEXT_TOKENS = 512`.
- `VALLF.__init__`: `num_quantizers = 8`; the AR audio embedding has `NUM_AUDIO_TOKENS + 1 + int(prepend_bos)` rows, with id `NUM_AUDIO_TOKENS` used as PAD/EOS and `+1` as BOS.
- `VALLF.forward`: `nar_stage = self.rng.choices(range(1, num_quantizers), ...)` picks one NAR stage per step, matching the paper's random stage sampling (0-indexed in code).
- `VALLF.inference`: a `while True` AR loop that stops on EOS or on a hard cap (Lesson 10.3).

These lines show one faithful reading of the paper; they are not evidence of what the authors' own system does.

**Break cases:**
- counting NAR passes per frame instead of per codebook;
- forgetting the EOS step or the prompt frames when sizing context;
- assuming a longer prompt is free: it lengthens every AR step's attention;
- assuming the NAR prompt is codebook 1 only (it is all eight, summed).

**Worked Example (10 s target, 3 s prompt, VALL-E grid):**
*Input.* $r = 75$ Hz, $Q = 8$, $V = 1024$, prompt 3 s, target 10 s.

*Steps.*
- Target frames $T = 10 \times 75 = 750$; prompt frames $T' = 3 \times 75 = 225$.
- Bit rate $75 \times 8 \times \log_2 1024 = 75 \times 8 \times 10 = 6000$ bit/s, matching "6K bitrates" (**D**, CLM-026).
- AR passes: $750$ token steps $+ 1$ EOS step $= 751$.
- NAR passes: $Q - 1 = 7$.
- Total sequential passes: $751 + 7 = 758$. A flat AR sequence needs $750 \times 8 = 6000$ (+1).
- Context at the last AR step: $225 + 750 = 975$ audio positions plus phonemes.

*Hypothetical timing (assumed numbers, arithmetic only).* If one AR pass takes 12 ms and one NAR pass 30 ms, generation takes $751 \times 0.012 + 7 \times 0.030 = 9.222$ s for 10 s of audio, a real-time factor of about 0.92 before the codec decoder runs.

*Result.* The hybrid design needs about 7.9 times fewer sequential passes than the flat sequence ($6000 / 758$), but 751 of the 758 passes are still AR.

*Interpretation and limits.* Step counts are not wall time; the AR per-step cost grows with context. The lever that matters is the number of AR steps, which Lesson 10.4 attacks.

**Knowledge Check:** Why does the number of NAR passes not depend on utterance length? Why does a longer prompt raise the cost of every AR step but not the number of AR steps?

**Guided Practice:** For 6 s, 20 s and 60 s targets on the VALL-E grid with a 3 s prompt, compute AR passes (with EOS), NAR passes, the flat-AR alternative, and audio context at the last AR step.

**Feedback Contract:**
- *Expected Evidence*: AR passes 451, 1501, 4501; NAR passes 7 in every case; flat AR 3600, 12000, 36000 (+1); final context 675, 1725, 4725 audio positions (plus phonemes).
- *Common Failure*: multiplying NAR passes by $T$; dropping the prompt from context.
- *Diagnostic Hint*: NAR passes are parallel over time; only $Q$ sets their count.
- *Concept to Revisit*: Codec token grid; AR/NAR factorisation.

**Learning Outcome:** Derive sequential passes, context length and bit rate for any RVQ codec LM from $(r, Q, V)$ and durations.

*(Effort: 60m instruction, 35m practice)*

### Lesson 10.2 — Zero-Shot Prompting and In-Context Voice Cloning

**Engineering Question:**
What exactly does the model copy from a 3-second prompt, and how do you know whether cloning worked?

**Concepts & Definitions:**

- **Acoustic prompt:** the codec tokens of an enrolled recording placed before the generated tokens. VALL-E's abstract frames cloning as needing "only a 3-second enrolled recording" (**O**, CLM-002).
- **Prompt transcript:** VALL-E concatenates prompt phonemes and target phonemes, so the prompt must be transcribed; transcript errors become alignment errors.
- **VALL-E vs VALL-E-continual:** in the main setting the 3 s prompt is cropped from *another* utterance of the same speaker; in "continual" the prompt is the first 3 s of the ground-truth utterance and the model continues it (**O**, CLM-004).
- **Speaker similarity (SIM):** cosine similarity between speaker embeddings of prompt and output from a fixed speaker-verification model (VALL-E uses WavLM-TDNN).
- **Round-trip WER:** transcribe the output with a fixed ASR model and score against the input text (VALL-E uses HuBERT-Large CTC without LM fusion).
- **Transcript-free cloning:** a speaker encoder extracts timbre so no prompt transcript is needed; Confucius4-TTS (2026) reports this across 14 languages (**O**, CLM-029, abstract-level).

**Mechanism Explanation:**

In-context cloning is conditioning, not adaptation: no weights change. Whatever the prompt carries — timbre, channel, room, emotion — is evidence the LM continues.
- VALL-E reports it "could keep the acoustic environment (e.g., reverberation) and emotion" of the prompt (**O**, CLM-004).
- A noisy or reverberant prompt therefore yields noisy or reverberant output; a prompt in one language and target text in another depends on cross-lingual training (VALL-E X, Confucius4-TTS).
- VALL-E 2's broader-impacts text states that similarity and naturalness depend on prompt length, quality and background noise; the shape of that dependence is a hypothesis to measure (**H**, CLM-024).

**Quantitative Model / Derivation:**

Reported cloning numbers are a tuple, not a score: (SIM model, ASR model, normaliser, prompt protocol, test set). VALL-E Table 2 on LibriSpeech test-clean 4-10 s, all author-reported (**O**, CLM-004):

| system | WER (%) | SIM |
|---|---|---|
| Ground truth | 2.2 | 0.754 |
| YourTTS | 7.7 | 0.337 |
| VALL-E (prompt from another utterance) | 5.9 | 0.580 |
| VALL-E-continual (prompt = first 3 s) | 3.8 | 0.508 |

Normalise against ground truth before comparing:

$$
\rho_{\text{SIM}} = \frac{\text{SIM}_{\text{sys}}}{\text{SIM}_{\text{GT}}}, \qquad \Delta_{\text{WER}} = \text{WER}_{\text{sys}} - \text{WER}_{\text{GT}}
$$

where:

- $\text{SIM}_{\text{sys}}$, $\text{SIM}_{\text{GT}}$: similarity of system output and of real same-speaker speech, under the same verification model and protocol;
- $\text{WER}_{\text{sys}}$, $\text{WER}_{\text{GT}}$: round-trip WER of system output and of the real recordings, under the same ASR and normaliser;
- $\rho_{\text{SIM}}$ is dimensionless; $\Delta_{\text{WER}}$ is in percentage points.

*Step-by-step.*

1. VALL-E: $\rho_{\text{SIM}} = 0.580 / 0.754 = 0.769$; $\Delta_{\text{WER}} = 5.9 - 2.2 = 3.7$ points.
2. YourTTS: $\rho_{\text{SIM}} = 0.337 / 0.754 = 0.447$; $\Delta_{\text{WER}} = 5.5$ points.
3. VALL-E 2 Table 1 (reference-utterance prompt, single sampling) reports ground truth SIM 0.779 and VALL-E 2 ($G=1$) 0.643: $\rho_{\text{SIM}} = 0.825$ (**O**, CLM-007).
4. The ground-truth SIM itself moved from 0.754 to 0.779 (and to 0.905 under the 3 s prefix protocol) between papers. Raw SIM values from different papers are **not comparable**; ratios to their own ground truth are less wrong but still protocol-bound.

*Why continual has lower SIM but lower WER.* The continual prompt comes from the same utterance, so the text is in-domain and the transition is natural (lower WER), but SIM is measured against the prompt's 3 s, a different reference set than the other-utterance protocol. Treat it as a different task, not a better system.

**Break cases:**
- prompt transcript wrong or missing: the LM aligns the wrong phonemes to the prompt audio;
- prompt with music or reverb: the output reproduces it;
- comparing a vendor's SIM to a paper's SIM;
- measuring SIM once per file, hiding drift across a long paragraph.

**Worked Example (normalising two reports):**
*Input.* Your in-house run on your own test set reports SIM 0.61 and WER 3.0% for model A, with your own ground-truth reference pairs at SIM 0.72 and WER 1.9%. A paper reports SIM 0.643 and WER 1.5% for model B with ground truth 0.779 and 1.6%.

*Steps.* Model A: $\rho = 0.61/0.72 = 0.847$, $\Delta_{\text{WER}} = 1.1$ points. Model B: $\rho = 0.643/0.779 = 0.825$, $\Delta_{\text{WER}} = -0.1$ points.

*Result.* On raw SIM, B looks better (0.643 vs 0.61); on ratios A looks closer to its ground truth. Neither comparison is valid: the test sets, ASR and SV models differ.

*Interpretation and limits.* The only defensible comparison runs both models through the same pipeline and prompts (LAB C).

**Knowledge Check:** Why can a system's SIM exceed the "ground-truth" SIM under some protocols? What does a prompt transcript error do to a VALL-E-style model that a transcript-free model avoids?

**Guided Practice:** Using VALL-E Table 3 (SMOS 4.38 VALL-E, 3.45 YourTTS, 4.5 ground truth), compute each system's SMOS gap to ground truth. Then write the five-field tuple that must accompany any SIM number in your team's reports.

**Feedback Contract:**
- *Expected Evidence*: gaps $4.5 - 4.38 = 0.12$ and $4.5 - 3.45 = 1.05$; the paper's "+0.93 SMOS" is $4.38 - 3.45$. Tuple: SV model and checkpoint, ASR model and normaliser, prompt protocol (length, same/other utterance, transcript source), test set and duration filter, number of runs/seeds.
- *Common Failure*: treating SMOS (human) and SIM (embedding) as the same scale.
- *Diagnostic Hint*: if the ground-truth row is missing from a report, you cannot interpret its SIM.
- *Concept to Revisit*: Acoustic prompt; metric protocol.

**Learning Outcome:** State what a cloning prompt transfers and report SIM/WER only with the protocol that makes them interpretable.

*(Effort: 55m instruction, 35m practice)*

### Lesson 10.3 — Decoding Stability: Sampling, Repetition-Aware Sampling and Length Guards

**Engineering Question:**
Why does a codec LM repeat, skip or never stop, and which decoding mechanisms bound each failure?

**Concepts & Definitions:**

- **Unconstrained alignment:** nothing forces the AR stage's attention over text to move forward monotonically. VALL-E §6 attributes unclear, missed or duplicated words to "disordered attention alignments" with no constraints (**O**, CLM-005).
- **Sampling vs beam search:** VALL-E samples in the AR stage because "beam search may lead the LM into an infinity loop," and decodes NAR greedily (**O**, CLM-003).
- **Repetition-aware sampling (RAS):** VALL-E 2 Algorithm 1 — draw by nucleus sampling; if the drawn code is too frequent in a recent window, replace it with a random sample from the model distribution (**O**, CLM-006).
- **Length guards:** hard minimum and maximum generated-token counts tied to the text length. EOS is masked below the minimum; generation is cut at the maximum.
- **Runaway cap:** a last-resort maximum such as "16 audio frames per text token" in the unofficial lifeiteng/vall-e loop (**O**, CLM-013).

**Mechanism Explanation:**

Three failures, one root:
1. **Repetition:** attention returns to an earlier region; low-entropy steady segments (silence, sustained vowels) make the same code likely again; nucleus sampling with small top-p keeps re-drawing it. Beam search makes this worse because repeated paths can have high likelihood.
2. **Skipping:** attention jumps forward; output is shorter and loses words.
3. **Runaway / premature stop:** EOS never wins, or wins too early.

RAS targets 1; length guards bound 3; neither fixes 2, which only round-trip WER detects.

**Quantitative Model / Derivation:**

Algorithm 1, step 4, as printed (**O**, CLM-006):

$$
r = \frac{1}{K_{\text{win}}} \sum_{k=0}^{K_{\text{win}}} \mathbb{1}\!\left[c_{t'} = c_{t'-k}\right], \qquad \text{resample if } r > t_r
$$

where:

- $c_{t'}$ is the code just drawn by nucleus sampling with top-p $v$;
- $c_{t'-k}$ is the code $k$ positions earlier in the preceding code sequence (prompt codes followed by generated codes);
- $K_{\text{win}}$ is the window size and $t_r$ the repetition threshold ratio; the paper's experiments use $K_{\text{win}} = 10$, $t_r = 0.1$, and sweep $v$ from 0.0 to 0.8 in steps of 0.1;
- $\mathbb{1}[\cdot]$ is 1 when the codes match, else 0.

*Step-by-step reading.*

1. The sum runs from $k = 0$, and $c_{t'} = c_{t'-0}$ always holds, so the sum is $1 + m$ where $m$ is the number of matches at lags $1..10$.
2. With the $1/K_{\text{win}}$ normaliser, $r = (1 + m)/10$.
3. $r > 0.1 \iff (1 + m)/10 > 0.1 \iff m \ge 1$: RAS fires whenever the draw appeared **at least once** in the previous 10 codes.
4. On trigger, step 6 samples from the unchanged distribution $p$, so the same code can be drawn again with its own probability.

*The code port.* At CosyVoice `074ca6dc9e80a2f424f1f74b48bdd7d3fea531cc`, `cosyvoice/utils/common.py::ras_sampling` (**O**, CLM-009):

```text
top_ids = nucleus_sampling(weighted_scores, top_p=0.8, top_k=25)
rep_num = (tensor(decoded_tokens[-10:]) == top_ids).sum()
if rep_num >= 10 * 0.1:
    weighted_scores[top_ids] = -inf
    top_ids = random_sampling(weighted_scores, ...)   # softmax over the rest
```

Comparing the two precisely (**D**, CLM-010):
- *Trigger:* the code uses `>=` on a count, the paper `>` on a ratio that includes $k=0$. At these constants both reduce to $m \ge 1$ over the previous 10 codes. They diverge at other constants: with $t_r = 0.15$ the paper still fires at $m \ge 1$ ($r = 0.2$), the code needs $m \ge 2$ ($\ge 1.5$).
- *Resample set:* the code masks the repeated code to $-\infty$ first, so it can never re-draw it; the paper's step 6 can.
- *Window content:* the code's `decoded_tokens` is `out_tokens`, the generated tokens only; the paper defines the preceding sequence as prompt plus generated codes, so early steps can match prompt codes in the paper's reading.
- *Nucleus:* the code's `nucleus_sampling` caps both cumulative probability (0.8) and count (25).

**Length guards (code).** `TransformerLM.inference` at the same commit (**O**, CLM-011):
- `min_len = int((text_len - prompt_text_len) * 2)` and `max_len = int((text_len - prompt_text_len) * 20)`, where lengths are in text tokens after BPE;
- `sampling_ids` sets the EOS logit to `-inf` while `i < min_len`;
- the loop runs at most `max_len` steps and breaks when the sampled id is EOS.

The unofficial lifeiteng/vall-e `VALLF.inference` stops when the argmax or the sample is EOS, or when generated frames exceed `x_lens.max() * 16`, and raises `SyntaxError("well trained model shouldn't reach here.")` if EOS arrives immediately (**O**, CLM-013).

**The serving-path trap.** `Qwen2LM.inference_wrapper` has a vLLM branch that builds `SamplingParams(top_k=sampling, stop_token_ids=..., min_tokens=min_len, max_tokens=max_len)`. That branch keeps the length guards but **never calls `ras_sampling`**, and because the caller, `CosyVoiceModel.llm_job` in `cosyvoice/cli/model.py` (inherited unchanged by `CosyVoice2Model` and `CosyVoice3Model`), calls `self.llm.inference(text=..., ...)` with no `sampling` argument, the integer default 25 becomes plain top-k (**O**, CLM-012). Whether this raises repetition in practice is a hypothesis for LAB B and Incident 10.1 (**H**, CLM-025).

```mermaid
flowchart TD
    D["draw code by top-p/top-k"] --> M{"draw seen in<br/>last 10 generated codes?"}
    M -- "no" --> K["keep draw"]
    M -- "yes" --> X["mask that code; resample<br/>from the remaining softmax"]
    K --> E{"EOS and i >= min_len?"}
    X --> E
    E -- "yes" --> S["stop"]
    E -- "no" --> L{"i + 1 = max_len?"}
    L -- "yes" --> S
    L -- "no" --> D
```
- Legend: reference (non-vLLM) CosyVoice path at the pinned commit; i: generated-token index; EOS is masked while i < min_len.

**Break cases:**
- porting RAS constants without the `>=`/`>` and $k=0$ conventions;
- enabling an accelerated engine that drops RAS;
- `max_len` from text tokens when the text is mostly digits or symbols that expand on reading;
- prompt text counted into `text_len` but subtracted wrongly (the code subtracts `prompt_text_len`).

**Worked Example (one RAS decision and one guard):**
*Input.* Last 10 generated codes: `[512, 77, 77, 77, 300, 9, 77, 41, 41, 6]`. The model's distribution at this step after nucleus filtering gives $p(77) = 0.6$, $p(41) = 0.3$, other codes $0.1$ in total. Nucleus sampling draws 77.

*Steps.*
- Matches at lags 1..10: $m = 4$ (code 77 appears 4 times).
- Paper: $r = (1+4)/10 = 0.5 > 0.1$, resample from $p$: 77 again with probability 0.6.
- Code: `rep_num = 4 >= 1.0`, mask 77, resample: 41 with probability $0.3/0.4 = 0.75$, others $0.25$, 77 never.
- Had the draw been code 1000 ($m = 0$): paper $r = 0.1$, not $> 0.1$; code `0 >= 1.0` false; both keep it.
- Guard: a target of 40 new text tokens gives `min_len` $= 80$ and `max_len` $= 800$ speech tokens; at 25 Hz that bounds audio to $3.2$ s to $32$ s (**D**, CLM-026).

*Result.* Same trigger, different escape: the code forces a change, the paper only re-rolls.

*Interpretation and limits.* Under a uniform null with $V = 6561$ and a 10-code window, a draw repeats by chance with probability $1 - (1 - 1/6561)^{10} \approx 0.0015$ ($\approx 0.0097$ at $V = 1024$). Real speech tokens repeat far more often in silences and steady vowels, so RAS fires on normal speech too; that is why the resample must still follow the model distribution rather than a uniform one.

**Knowledge Check:** Why does masking EOS below `min_len` prevent one failure but risk another? Which of repetition, skipping and runaway does RAS not address?

**Guided Practice:** (a) For the same window, compute paper and code decisions for draws 41 and 300 at $t_r = 0.1$ and at $t_r = 0.15$. (b) Compute `min_len`, `max_len` and the audio bounds for 12 and 150 new text tokens at 25 Hz.

**Feedback Contract:**
- *Expected Evidence*: (a) 41: $m = 2$; $t_r = 0.1$: paper $r = 0.3$ fires, code $2 \ge 1$ fires; $t_r = 0.15$: paper fires, code $2 \ge 1.5$ fires. 300: $m = 1$; $t_r = 0.1$: both fire; $t_r = 0.15$: paper $r = 0.2 > 0.15$ fires, code $1 \ge 1.5$ does **not**. (b) 12 tokens: 24 and 240, i.e. 0.96 s to 9.6 s; 150 tokens: 300 and 3000, i.e. 12 s to 120 s.
- *Common Failure*: treating $r$ as $m / K_{\text{win}}$ (dropping the $k = 0$ term).
- *Diagnostic Hint*: write out $m$ first, then each rule's inequality in terms of $m$.
- *Concept to Revisit*: Repetition-aware sampling; length guards.

**Learning Outcome:** Explain, reproduce and port repetition-aware sampling and length guards, and check that every serving path applies them.

*(Effort: 75m instruction, 40m practice)*

### Lesson 10.4 — Token Rate as the Latency Lever: Grouped Codes and Low-Rate Tokens

**Engineering Question:**
How can the number of AR steps per second of speech be cut, and what does each cut cost in quality?

**Concepts & Definitions:**

- **AR step rate:** sequential AR steps per second of output audio, $r_{\text{AR}} = r / G$ for a single stream with group size $G$.
- **Grouped code modeling (VALL-E 2):** the AR model emits $G$ consecutive codebook-1 codes per step; within a group the codes are modelled non-autoregressively (Eq. 18-20). The paper evaluates $G = 1, 2, 4, 8$ with a shared NAR model (**O**, CLM-007).
- **Low-rate tokens:** tokenizers that produce fewer tokens per second, e.g. CosyVoice 2's 25 Hz supervised tokens (Lesson 10.5), TaDiCodec's 6.25 Hz single codebook (**O**, CLM-029, abstract-level).
- **Continuous next-token diffusion:** VibeVoice generates continuous latent frames autoregressively with a diffusion head per frame (**O**, CLM-027, abstract-level). Its acoustic tokenizer runs at 7.5 Hz: a 3,200-fold reduction of 24 kHz audio, $24000 / 3200 = 7.5$ frames/s (**O**, CLM-030, author-reported). Each frame costs one LM step **plus** a diffusion-head sampling loop, and the latents are continuous, so $b = r \cdot Q \cdot \log_2 V$ does not apply.

**Quantitative Model / Derivation:**

$$
N_{\text{AR}} = \left\lceil \frac{D \cdot r}{G} \right\rceil + 1, \qquad b = r \cdot Q \cdot \log_2 V
$$

where:

- $N_{\text{AR}}$ is the number of sequential AR steps for $D$ seconds, including the EOS step;
- $D$ is output duration (s), $r$ the token frame rate (Hz), $G$ the group size (codes per AR step, $G = 1$ for no grouping);
- $b$ is the nominal bit rate (bit/s) of the token stream, $Q$ the number of parallel codebooks, $V$ the codebook size.

*Step-by-step.*

1. $D \cdot r$ is the number of frames (Lesson 10.1).
2. Dividing by $G$ counts AR steps when $G$ frames are emitted per step; the ceiling covers a last, padded group (the paper's sums assume $T$ divisible by $G$).
3. $b$ is an upper bound on information per second; it says nothing about how predictable the tokens are.
4. Halving $r$ or doubling $G$ halves AR steps, but each step must now commit to more audio at once, which is harder.

*Author-reported trade-off.* VALL-E 2 Table 1, single sampling, reference-utterance prompt (**O**, CLM-007):

| $G$ | AR steps for 10 s at 75 Hz | SIM | WER (%) |
|---|---|---|---|
| 1 | 751 | 0.643 | 1.5 |
| 2 | 376 | 0.635 | 1.5 |
| 4 | 189 | 0.615 | 2.2 |
| 8 | 95 | 0.566 | 4.2 |

(Step counts are this module's arithmetic with EOS; SIM/WER are the paper's. Re-trained VALL-E baseline: 0.633 / 3.1; ground truth 0.779 / 1.6.)

**Mechanism Explanation:**

Grouping to 2 was close to free in that setup; at 8 it cost 0.077 SIM and 2.7 WER points against $G = 1$. The authors attribute part of the $G = 2$ gain to shorter contexts easing long-sequence modelling. The same logic drives the 2025-2026 move to 25 Hz, 12.5 Hz and sub-10 Hz tokens: fewer, richer tokens per second, with a stronger decoder after the LM (flow matching, diffusion) recovering detail.

**Break cases:**
- comparing step counts instead of wall time when one system adds a diffusion head per step;
- reading $b$ as quality; a 317 bit/s semantic stream relies on a heavy decoder for timbre;
- grouping without retraining (group embedding and prediction layers are part of the model).

**Worked Example (10 s, five token contracts):**
*Input.* 10 s of speech.

*Steps.*
- VALL-E, EnCodec 75 Hz, $G = 1$: $750 + 1 = 751$ AR steps; $b = 6000$ bit/s.
- VALL-E 2, $G = 2$: $\lceil 750/2 \rceil + 1 = 376$ AR steps.
- CosyVoice 2, 25 Hz FSQ, $V = 6561$, $Q = 1$: $250 + 1 = 251$ AR steps; $b = 25 \times \log_2 6561 = 316.99$ bit/s (**D**, CLM-026).
- TaDiCodec, 6.25 Hz, 0.0875 kbps single codebook (abstract): $62.5$ frames, so 63 tokens plus EOS; implied bits per token $87.5 / 6.25 = 14$, i.e. $V = 2^{14} = 16384$ if bitrate $= r \log_2 V$ (a derivation, not a quoted codebook size).
- VibeVoice, 7.5 Hz continuous latents: $75$ frames, so 75 LM steps (plus whatever stop mechanism the system uses), each followed by a diffusion-head loop; the step count is low but the per-step cost is not comparable to a single softmax draw.

*Result.* From 751 to about 64 AR steps for the same 10 s: more than 10x fewer sequential decisions.

*Interpretation and limits.* The 2025 frontier (Llasa and Spark-TTS with single-stream tokens, IndexTTS2 with token-count duration control) is largely a search over this axis (**O**, CLM-027). Every lower-rate tokenizer moves work to its decoder; measure end-to-end time to first audio and RTF (Speech Module 11).

**Knowledge Check:** Why can $G = 2$ improve WER while $G = 8$ hurts it? What does a 14-bit-per-token stream at 6.25 Hz need from its decoder that a 6 kbps RVQ stream does not?

**Guided Practice:** For 30 s of audio, compute AR steps (with EOS) for 75 Hz with $G = 1, 2, 4, 8$ and for 25 Hz with $G = 1$; then compute $b$ for 50 Hz tokens with $V = 4096$ (CosyVoice 1) and compare it with the 25 Hz FSQ stream.

**Feedback Contract:**
- *Expected Evidence*: 75 Hz: 2251, 1126, 564 ($\lceil 562.5 \rceil + 1$), 283 ($\lceil 281.25 \rceil + 1$); 25 Hz: 751. CosyVoice 1: $50 \times 12 = 600$ bit/s vs 316.99 bit/s.
- *Common Failure*: forgetting the ceiling for a partial group.
- *Diagnostic Hint*: compute frames first, then groups, then add EOS.
- *Concept to Revisit*: Token rate; grouped code modeling.

**Learning Outcome:** Predict AR step counts from a token contract and weigh a rate reduction against reported quality loss.

*(Effort: 50m instruction, 30m practice)*

### Lesson 10.5 — Semantic-Token LMs: The CosyVoice Two-Stage Design

**Engineering Question:**
Why do current open systems put an LLM over single-codebook ASR-supervised tokens and hand acoustics to a flow-matching model, and what constants govern that pipeline?

**Concepts & Definitions:**

- **Supervised semantic tokens:** tokens learned inside an ASR encoder so they must preserve what is said. CosyVoice inserts vector quantization after the first six encoder layers of SenseVoice-Large, with a single codebook of 4,096 codes (**O**, CLM-014).
- **Finite scalar quantization (FSQ):** CosyVoice 2 projects features to $D$ dimensions, bounded-rounds each to an integer in $[-K_{\text{fsq}}, K_{\text{fsq}}]$, and reads the token as a base-$(2K_{\text{fsq}}+1)$ number; the tokenizer runs at 25 tokens/s (**O**, CLM-015).
- **Text-speech LM:** CosyVoice 2 initialises its LM from Qwen2.5-0.5B; CosyVoice 3 scales it to 1.5B with 1M hours over 9 languages and 18 Chinese accents/dialects, plus DiffRO post-training (**O**, CLM-017, CLM-019).
- **Streaming interleave:** for streaming, text and speech tokens are mixed at a fixed N:M ratio and a filling token is predicted at text positions (**O**, CLM-017); the pinned config uses `mix_ratio: [5, 15]` (**O**, CLM-018).
- **Token-to-mel flow matching:** a chunk-aware causal flow-matching model turns 25 Hz tokens into 50 Hz mel at 24 kHz (up-sampling ratio 2); a vocoder makes the waveform (Speech Modules 08, 09).

**Quantitative Model / Derivation:**

$$
\mu = \sum_{j=0}^{D-1} \bar h_j \,(2K_{\text{fsq}}+1)^j, \qquad |\mathcal V| = (2K_{\text{fsq}}+1)^D
$$

where:

- $\bar h_j$ is the rounded value of dimension $j$, shifted to $\{0, \dots, 2K_{\text{fsq}}\}$ for indexing;
- $D$ is the FSQ dimension and $K_{\text{fsq}}$ the level bound;
- $\mu$ is the token id and $|\mathcal V|$ the vocabulary size.

*Step-by-step.*

1. Each dimension has $2K_{\text{fsq}} + 1$ levels; $D$ dimensions give $(2K_{\text{fsq}}+1)^D$ combinations, each a distinct id.
2. The config's `speech_token_size: 6561` fixes $|\mathcal V|$ (**O**, CLM-018). Algebra alone allows $6561 = 3^8 = 9^4 = 81^2$, i.e. $(K_{\text{fsq}}, D) = (1, 8)$, $(4, 4)$ or $(40, 2)$, and the paper gives only the $(2K_{\text{fsq}}+1)$-ary scheme. The **third-party** S3Tokenizer reimplementation of the CosyVoice 2 tokenizer (`xingchensong/S3Tokenizer` @ `9bf5d845b5e043ffaf4657f4942939091c7697a2`, `s3tokenizer/model_v2.py::FSQCodebook`) uses 3 levels per dimension and `project_down = Linear(dim, 8)`, asserting `3**8 == codebook_size`: $K_{\text{fsq}} = 1$ (values in $\{-1, 0, 1\}$), $D = 8$ (**O**, CLM-016; not the authors' code, whose tokenizer ships as an ONNX file). Each token is therefore eight ternary decisions about an 8-dimensional projection of the encoder state.
3. Utilisation sets usable entropy: CosyVoice 2 Table 4 reports VQ using 963 of 4,096 codes (23%) and FSQ 6,561 of 6,561 (100%), with lower ASR error for FSQ (**O**, CLM-015). The per-token entropy ceiling is $\log_2 963 = 9.91$ bits for that VQ versus $\log_2 6561 = 12.68$ bits.

*Pinned constants.* `examples/libritts/cosyvoice2/conf/cosyvoice2.yaml` at `074ca6dc`: `sample_rate 24000`, `token_frame_rate 25`, `token_mel_ratio 2`, `speech_token_size 6561`, `mix_ratio [5, 15]`, `pre_lookahead_len 3`, sampling `ras_sampling` with `top_p 0.8`, `top_k 25`, `win_size 10`, `tau_r 0.1`. `Qwen2LM` sets EOS = `speech_token_size`, `fill_token` = `speech_token_size + 2`, an output layer of `speech_token_size + 3` classes and three stop ids (**O**, CLM-018). These are training-recipe values; whether each released checkpoint ships the same inference config is `TODO_VERIFY` (CLM-018), so read the checkpoint's own YAML before relying on them.

```mermaid
sequenceDiagram
    participant TXT as "text tokens"
    participant LM as "Qwen2LM"
    participant FM as "flow matching (chunk-aware)"
    participant VOC as "vocoder"
    TXT->>LM: 5 text tokens
    LM->>LM: emit 15 speech tokens (25 Hz)
    LM-->>TXT: fill token, request next 5 text tokens
    LM->>FM: token chunk
    FM->>FM: upsample x2 to 50 Hz mel
    FM->>VOC: mel chunk
    VOC-->>VOC: 480 samples per mel frame at 24 kHz
```
- Legend: ratios from the pinned CosyVoice 2 config; chunk sizes for latency belong to Speech Module 11.

**Mechanism Explanation:**

The design separates *what is said and when* (LM over ASR-supervised tokens) from *how it sounds* (flow matching conditioned on prompt speaker features).
- Supervised tokens make content easier for the LM to keep, which targets the skipping/duplication failure of acoustic-token LMs.
- Speaker timbre is carried by the prompt features in the flow-matching stage and by prompt tokens in the LM, not by the semantic tokens alone.
- Pretrained text-LLM initialisation brings text understanding and tokenisation but also the LLM's sampling infrastructure (and its serving engines, see Lesson 10.3).
- CosyVoice 2's §6 limitations (few languages, degradation for languages with overlapping character sets, no instruction-level timbre control, weak singing) mark where the design is not yet a default (**O**, CLM-017).

**Break cases:**
- token-rate or mel-ratio mismatch between LM and flow model checkpoints;
- assuming the 6561-code stream carries speaker identity by itself;
- a VQ tokenizer with collapsed codebook use;
- training config values assumed to equal a released checkpoint's inference config.

**Worked Example (10 s through the CosyVoice 2 pipeline):**
*Input.* 10 s output, constants above, streaming with mix ratio 5:15.

*Steps.*
- Speech tokens: $25 \times 10 = 250$; mel frames: $250 \times 2 = 500$ (50 Hz).
- Samples per mel frame: $24000 / 50 = 480$; total samples $500 \times 480 = 240000 = 10 \times 24000$.
- Each 5-text-token chunk yields 15 speech tokens $= 15/25 = 0.6$ s of audio, i.e. 3 speech tokens per text token in the interleaved phase.
- 250 speech tokens need $\lceil 250/15 \rceil = 17$ interleave chunks (the last partial).
- Nominal token bit rate $316.99$ bit/s versus $6000$ bit/s for VALL-E's grid.

*Result.* One stream, one AR step per 40 ms of audio, and a mel grid that maps 1:2 onto tokens.

*Interpretation and limits.* The 3:1 speech:text ratio is a training-format constant, not a speaking rate. In the pinned `Qwen2LM` training code the interleaved format is applied (with probability 0.5) only to utterances whose speech/text token ratio exceeds $15/5 = 3$; once text runs out, the remaining speech tokens follow and then EOS (**O**, CLM-018).

**Knowledge Check:** Why does 100% codebook utilisation matter more for an LM target than for a codec reconstruction target? What does the flow-matching stage need from the prompt that the LM tokens do not carry?

**Guided Practice:** For a 4 s utterance compute tokens, mel frames, samples and interleave chunks. Then compute $(2K_{\text{fsq}}+1)^D$ and bits per token for the S3Tokenizer shape $(1, 8)$ and for the two other factorizations of 6561, $(4, 4)$ and $(40, 2)$, and state what differs between them. Finally, give the token id $\mu$ for $\bar h = (2, 0, 0, 0, 0, 0, 0, 1)$ (index $j = 0$ first) with $K_{\text{fsq}} = 1$.

**Feedback Contract:**
- *Expected Evidence*: 100 tokens; 200 mel frames; 96,000 samples; $\lceil 100/15 \rceil = 7$ chunks. All three factorizations give 6561 codes and $12.68$ bits/token; the factorization changes geometry (levels per axis, number of axes the projection must separate), not capacity. $\mu = 2 \cdot 3^0 + 1 \cdot 3^7 = 2 + 2187 = 2189$.
- *Common Failure*: confusing token rate (25 Hz) with mel rate (50 Hz).
- *Diagnostic Hint*: write the chain tokens -> mel -> samples with each ratio.
- *Concept to Revisit*: Supervised semantic tokens; FSQ.

**Learning Outcome:** Explain the semantic-token LM plus flow-matching architecture with its pinned constants and its tokenizer trade-offs.

*(Effort: 60m instruction, 35m practice)*

### Lesson 10.6 — Consent, Watermarking and the Cloning Threat Model

**Engineering Question:**
What must a zero-shot cloning product record and embed so that misuse is prevented where possible and detectable where not, and how strong is the detection really?

**Concepts & Definitions:**

- **Consent protocol:** VALL-E 2's broader-impacts text says a deployment to unseen speakers "should include a protocol to ensure that the speaker approves the use of their voice and a synthesized speech detection model" (**O**, CLM-008). VALL-E names spoofing voice identification and impersonation as risks (**O**, CLM-005).
- **Proactive watermark:** a signal added at generation time and detected later, as opposed to a passive classifier that looks for generator artifacts.
- **AudioSeal:** a jointly trained generator and detector; the detector outputs a per-sample probability, so it localises watermarked regions, and an optional multi-bit message supports attribution. The authors state the detector weights must stay private, otherwise adversarial attacks could be forged; the arXiv record says it was published at ICML 2024 (**O**, CLM-020).
- **Attribution:** decode the message and match it to one of $N$ model/version IDs; the false attribution rate (FAR) grows with $N$.

**Mechanism Explanation:**

At `facebookresearch/audioseal` commit `1496f7662d6aa625602bb0dcd1b4997b63b47609` (**O**, CLM-021):
- `AudioSealWM.forward(x, sample_rate=None, message=None, alpha=1.0)` returns `x + alpha * wm`: an additive signal whose strength `alpha` scales.
- `get_watermark` warns if `sample_rate != 16000`: the model is 16 kHz, so 24 kHz TTS output must be resampled (and the watermark added at 16 kHz survives only if your pipeline handles that).
- The 16-bit card sets `nbits: 16`.
- `AudioSealDetector.detect_watermark(x, sample_rate=None, message_threshold=0.5, detection_threshold=0.5)` returns `detect_prob` = fraction of frames whose watermark probability exceeds 0.5, and a message with each bit thresholded at 0.5; the docstring warns the message is random when no watermark is present.

```mermaid
flowchart LR
    C["consent record<br/>voice ID, scope, expiry"] --> G["generate speech"]
    G --> WM["embed watermark<br/>message = model/version ID"]
    WM --> OUT["deliver audio + audit log"]
    OUT --> E["edits: codec, filter,<br/>speed, splicing"]
    E --> DET["detector (private weights)<br/>per-frame prob + message"]
    DET --> DEC["decision at calibrated<br/>threshold and FPR"]
```
- Legend: FPR: false-positive rate on human speech; the detector must not be shipped to clients.

**Quantitative Model / Derivation:**

Detection is a thresholded fraction; attribution is a message match:

$$
\hat p = \frac{1}{F}\sum_{f=1}^{F} \mathbb{1}\!\left[s_f > \theta_d\right], \qquad P_{\text{chance}}(\text{exact }n\text{-bit match}) = 2^{-n}
$$

where:

- $s_f$ is the detector's watermark probability for frame $f$ and $F$ the number of frames;
- $\theta_d$ is the detection threshold (library default 0.5);
- $\hat p$ is `detect_prob`, the flagged fraction (dimensionless);
- $n$ is the message length in bits (16 here).

*Step-by-step.*

1. $\hat p$ is a fraction of the clip, not a probability that the clip is watermarked; the clip-level decision needs a second threshold on $\hat p$ chosen for a target FPR.
2. A spliced clip with a short watermarked region gives a small $\hat p$ even when that region is detected perfectly; inspect the per-frame output, not only $\hat p$.
3. A random 16-bit string equals one given ID with probability $2^{-16} = 1/65536$; matching any of $N$ IDs exactly has probability $N/65536$, and nearest-Hamming attribution after edits is much weaker.

*Author-reported robustness.* AudioSeal Table 3 (threshold tuned for best accuracy on a balanced augmented set): average accuracy 0.96 (TPR/FPR 0.98/0.04) versus WavMark 0.85 (0.85/0.14); weakest under highpass filtering (0.61, TPR/FPR 0.82/0.60) and white noise (0.91). Table 4, at FPR $10^{-3}$ averaged over those edits: attribution accuracy 59.3% and FAR 8.96% at $N = 1000$ (**O**, CLM-022). Read the introduction's attribution claim against this table before promising attribution to a customer.

*False positives.* A user reported false positives on unwatermarked human voices in audioseal issue #14 (#17 was closed as its duplicate). The maintainers could not reproduce them on their own samples, the reporter supplied no audio, and the replies point at three usage errors: audio must be resampled to 16 kHz before insertion **and** detection, a clip counts as watermarked only above the 0.5 default threshold, and the detector is specific to AudioSeal's own watermark, so a third-party synthetic voice correctly reads as unwatermarked (it is not a passive deepfake detector). The issue was closed without a confirmed false positive (**O**, CLM-031). That is not evidence the FPR is zero: treat the false-positive rate on your own human speech, after your own resampling path, as unknown until measured (**H**, CLM-023).

**Break cases:**
- shipping the detector in a client app (white-box forging and removal);
- embedding at 16 kHz and then resampling, filtering or codec-compressing without re-testing;
- deciding on $\hat p > 0.5$ for clips that may be spliced;
- consent recorded for "a voice" rather than bound to a voice ID, scope and expiry;
- treating a watermark as a substitute for consent.

**Worked Example (detection fraction and chance matches):**
*Input.* A 10 s, 16 kHz clip in which a 2 s cloned segment carries the watermark; the detector outputs one probability per sample, all watermarked samples above 0.5 and no others.

*Steps.*
- $F = 10 \times 16000 = 160000$; flagged $2 \times 16000 = 32000$; $\hat p = 32000/160000 = 0.2$.
- A clip-level rule $\hat p > 0.5$ calls this clip "not watermarked."
- Chance of a random 16-bit message matching one specific ID: $1/65536 = 1.53 \times 10^{-5}$; matching any of 1,000 registered IDs: $1000/65536 = 0.0153$ (**D**, CLM-026).

*Result.* Localisation is the point of the method: the per-frame trace shows a 2 s watermarked island the fraction hides.

*Interpretation and limits.* Arithmetic only; real detector outputs are noisy and edits lower per-frame probabilities.

**Knowledge Check:** Why does detector secrecy belong in the threat model of an open-weights watermark? Why is attribution accuracy at $N = 1000$ much lower than detection accuracy?

**Guided Practice:** (a) Compute $\hat p$ for a 30 s clip with three watermarked 1.5 s segments and for a fully watermarked 4 s clip. (b) Write a consent record schema and the four edits you will test first, citing Table 3.

**Feedback Contract:**
- *Expected Evidence*: (a) $4.5/30 = 0.15$; $1.0$. (b) Voice ID, owner identity verification, scope (products, languages), expiry, revocation path, prompt audio hash, model/version message; edits highpass, white noise, speed change, a neural codec (Table 3's weakest or most relevant), plus your own channel.
- *Common Failure*: reading `detect_prob` as a calibrated probability.
- *Diagnostic Hint*: plot per-frame scores before choosing any clip-level rule.
- *Concept to Revisit*: Watermark threat model; consent protocol.

**Learning Outcome:** Design a consent and watermark layer with a calibrated decision rule and an explicit threat model.

*(Effort: 60m instruction, 35m practice)*

## 05 Literature & Production Source Map

**REFERENCE / BASELINE**

- [Neural Codec Language Models are Zero-Shot Text to Speech Synthesizers (VALL-E)](https://arxiv.org/abs/2301.02111) — Wang et al. (2023).
  - Reading pointers: §4.1 (EnCodec 75 Hz, 8 quantizers), §4.2.1-4.2.2 (AR prefix; NAR stage sampling and summed prompt embeddings, Eq. 4-6), §4.3 (sampling vs beam search), §5.2 Tables 2-3, §6 limitations (CLM-001 to CLM-005).
- [VALL-E 2](https://arxiv.org/abs/2406.05370) — Chen et al. (2024).
  - Reading pointers: §3.3 Grouped Code Modeling (Eq. 18-20), §3.4.1 Algorithm 1 (RAS), §4.1 setup ($K=10$, $t_r=0.1$, top-p sweep), Table 1, Broader Impacts (CLM-006 to CLM-008).
- [High Fidelity Neural Audio Compression (EnCodec)](https://arxiv.org/abs/2210.13438) — Défossez et al. (2022). The token contract VALL-E consumes; detail in Speech Module 04.
- [CosyVoice](https://arxiv.org/abs/2407.05407) — Du et al. (2024). §4.1 supervised semantic tokenizer (CLM-014).
- [CosyVoice 2](https://arxiv.org/abs/2412.10117) — Du et al. (2024). §2.2 FSQ (Eq. 1-2), §2.3 LM and streaming interleave, §2.4 chunk-aware flow matching, Table 4, §6 limitations (CLM-015, CLM-017).
- [Proactive Detection of Voice Cloning with Localized Watermarking (AudioSeal)](https://arxiv.org/abs/2401.17264) — San Roman et al. (ICML 2024 per the arXiv record). §3 method, Tables 3-4, threat model (CLM-020, CLM-022).
- Related baselines named but not re-read in this revision: [VALL-E X](https://arxiv.org/abs/2303.03926) (cross-lingual), [TorToiSe](https://arxiv.org/abs/2305.07243), [Seed-TTS](https://arxiv.org/abs/2406.02430), [WavMark](https://arxiv.org/abs/2308.12770) (AudioSeal's watermark baseline). No claims are drawn from them.

**CURRENT DEFAULT** (the module's recommended baseline, derived from CLM-009, CLM-011, CLM-012, CLM-015, CLM-019 and CLM-021; not an adoption survey): an LLM over single-stream, low-rate supervised speech tokens with a flow-matching token-to-mel stage (CosyVoice 2/3 class); sampling with repetition-aware resampling and text-proportional min/max length guards applied identically on every serving path; round-trip WER, repetition and length-hit rates and per-segment SIM as release gates; consent bound to a voice ID; a watermark on every output with a privately held detector and a threshold calibrated on your own human speech.

**WORKLOAD-DEPENDENT:** token rate and group size; top-p/top-k and RAS constants; length-guard ratios (languages and number-heavy text differ); prompt length and capture conditions; whether to use transcript-free prompting; watermark strength `alpha` and detection thresholds.

**FRONTIER / NEWER WORK** (author-reported, abstract-level unless noted; none is a universal replacement):

- Single-stream LLM-aligned AR: [Llasa](https://arxiv.org/abs/2502.04128) (Ye et al., 2025) — single-layer VQ codec, one Llama-style Transformer, train- and inference-time compute scaling; [Spark-TTS](https://arxiv.org/abs/2503.01710) (Wang et al., 2025) — BiCodec semantic tokens plus fixed-length global speaker tokens on Qwen2.5 (CLM-027).
- Duration control in AR: [IndexTTS2](https://arxiv.org/abs/2506.21619) (Zhou et al., 2025) — a mode that fixes the generated token count for precise duration plus a free mode; emotion/speaker disentangled. Changes Lesson 10.3: AR length need not be only a sampled EOS (CLM-027).
- Continuous next-token diffusion: [VibeVoice](https://arxiv.org/abs/2508.19205) (Peng et al., 2025) — reports a tokenizer with 80x better compression than EnCodec and up to 90 minutes / 4 speakers in a 64K context (CLM-027); the report body gives the acoustic tokenizer as a 3,200x compression of 24 kHz audio, i.e. 7.5 Hz (CLM-030).
- Fully NAR token generation: [MaskGCT](https://arxiv.org/abs/2409.00750) (Wang et al., 2024) — argues AR codec LMs lack robustness and duration controllability; masked text-to-semantic-to-acoustic without duration prediction. [OmniVoice](https://arxiv.org/abs/2604.00688) (Zhu et al., 2026) — diffusion-LM-style discrete NAR mapping text to multi-codebook tokens, 600+ languages, ethics appendix flags misuse (CLM-028).
- RL post-training: CosyVoice 3 DiffRO ([arXiv 2505.17589](https://arxiv.org/abs/2505.17589), CLM-019); [Audio8-TTS](https://arxiv.org/abs/2610.14776) (Cai et al., 2026) — SFT, GRPO on WER and SIM rewards, then a realism critic that needs a matched human reference per sentence (CLM-028). Changes Lesson 10.2: optimising WER+SIM is not the same as optimising prosody.
- Transcript-free cloning and low-rate tokenizers: [Confucius4-TTS](https://arxiv.org/abs/2608.11650) (Wang et al., 2026) — learnable speaker encoder, 14 languages, average WER 3.73% over six CV3-Eval cross-lingual directions; [TaDiCodec](https://arxiv.org/abs/2508.16790) (Wang et al., 2025) — 6.25 Hz, 0.0875 kbps single codebook. Abstracts only; bodies not read (CLM-029).

**LEGACY / INSUFFICIENT:** beam search on the AR stage; no length guards; SIM compared across papers; a single SIM per file for long-form; cloning any uploaded clip without consent; a watermark detector shipped to clients; "human parity" quoted without the metric protocol.

**PRODUCTION SOURCE TRACE**

- `lifeiteng/vall-e` @ `9c69096d603ce13174fb5cb025f185e2e9b36ac7` — **unofficial** VALL-E reimplementation; Microsoft did not release code. Files/symbols: `valle/models/macros.py::NUM_AUDIO_TOKENS`, `valle/models/valle.py::VALLF.__init__/forward/inference`. Re-read 2026-11-30 (**O**, CLM-013).
- `FunAudioLLM/CosyVoice` @ `074ca6dc9e80a2f424f1f74b48bdd7d3fea531cc` (main snapshot, not a release). Files/symbols: `cosyvoice/utils/common.py::ras_sampling/nucleus_sampling/random_sampling`; `cosyvoice/llm/llm.py::TransformerLM.inference/sampling_ids`, `Qwen2LM.__init__/inference_wrapper`; `examples/libritts/cosyvoice2/conf/cosyvoice2.yaml`; `cosyvoice/cli/model.py::CosyVoiceModel.llm_job` (the `llm.inference` call site; `llm.inference_bistream` for streamed text). Re-read 2026-11-30, wrapper method confirmed 2026-12-01 (**O**, CLM-009, CLM-011, CLM-012, CLM-018). The GitHub URL now redirects to `QwenAudio/CosyVoice`; the pinned commit is unaffected (CLM-031).
- `xingchensong/S3Tokenizer` @ `9bf5d845b5e043ffaf4657f4942939091c7697a2` — **third-party** reimplementation of the CosyVoice 2 speech tokenizer. File/symbol: `s3tokenizer/model_v2.py::FSQCodebook` (3 levels, 8 dims). Read 2026-12-01 (**O**, CLM-016).
  - Execution path: text + prompt -> `inference` builds prefix and `min_len`/`max_len` -> per step `sampling_ids` (EOS mask) -> `ras_sampling` -> stop on EOS/stop ids or `max_len`; with vLLM attached, `SamplingParams(top_k=25, ...)` replaces the per-step sampler.
- `facebookresearch/audioseal` @ `1496f7662d6aa625602bb0dcd1b4997b63b47609`. Files/symbols: `src/audioseal/models.py::AudioSealWM.forward/get_watermark`, `AudioSealDetector.detect_watermark`; `src/audioseal/cards/audioseal_wm_16bits.yaml`. Read 2026-11-29 (**O**, CLM-021).
- `facebookresearch/encodec` @ `0e2d0aed29362c8e8f52494baf3e6f99056b214f` — tokenizer contract only; owned by Speech Module 04.
- Scope: static inspection only; no synthesis was executed for this revision.

### LAYER 2: ENGINEERING PRACTICE LAYER

## 06 Engineering Labs

All labs follow `PREDICT → BUILD → MEASURE → EXPLAIN → BREAK → IMPROVE → FALSIFY`.

### LAB A — Token Contracts, Pass Counts and Context Budgets

- **Hardware:** CPU (arithmetic and source trace); optional GPU to time one model.
- **Objective:** build a calculator that, given $(r, Q, V, G)$, prompt and target durations, outputs AR/NAR passes, context length and bit rate; validate it against the pinned configs and against measured per-step times of one open model.
- **Pre-Registered Hypothesis:** AR step count predicts generation wall time within ±25% for a fixed model and hardware once per-step cost is fitted as a function of context length; it does not predict wall time across models.
- **Independent Variables:** token contract (VALL-E grid, $G = 2, 4$, CosyVoice 2 25 Hz), prompt length, target length.
- **Dependent Variables:** predicted steps and context; measured time per step versus context; total generation time; RTF.
- **Break & Falsify:** compare a model with a per-step diffusion head against one without at equal step counts.
- **Alignment:** Lessons 10.1, 10.4, 10.5.
- **Effort Estimate:** 3.5h.

### LAB B — Decoding Stability: RAS, Length Guards and Serving-Path Parity

- **Hardware:** CPU for the synthetic-logit replay; GPU/Colab for the CosyVoice part.
- **Objective:** implement paper and code RAS on synthetic logits; then run one CosyVoice 2/3 checkpoint on a fixed sentence set through the reference sampler and through an engine path without RAS, with identical guards.
- **Pre-Registered Hypothesis:** the path without RAS has a higher rate of repeated n-grams and `max_len` hits (CLM-025); RAS paper and code variants trigger identically at $K_{\text{win}} = 10$, $t_r = 0.1$ once the window holds only generated codes (in the first 10 steps the paper's window still contains prompt codes, Lesson 10.3), but differ in post-trigger repeat probability.
- **Independent Variables:** sampler (none, paper RAS, code RAS), top-p, `tau_r`, serving path, seed, sentence class (normal, long, repetitive, number-heavy).
- **Dependent Variables:** trigger rate, repeat-after-trigger rate, repeated-n-gram rate in ASR transcripts, insertion/deletion counts, `max_len`/`min_len` hit rates, output duration / expected duration.
- **Break & Falsify:** set `tau_r = 0.15`; remove the EOS mask; feed digits that expand on reading; disable RAS silently and see whether your dashboards notice.
- **Alignment:** Lesson 10.3 and Incident 10.1.
- **Effort Estimate:** 4h.

### LAB C — Zero-Shot Cloning Evaluation Under Prompt Control

- **Hardware:** GPU or Colab.
- **Objective:** measure SIM and round-trip WER as functions of prompt length (3/6/10/15 s), prompt condition (clean, noisy, reverberant) and prompt transcript (correct, wrong, absent where supported), with fixed SV and ASR models and a ground-truth reference row.
- **Pre-Registered Hypothesis:** SIM rises from 3 s to about 10 s and then flattens; noisy prompts lower SIM against a clean enrolment recording and raise WER (also report SIM against the prompt itself, which can move the other way); wrong transcripts raise WER more than they lower SIM (CLM-024).
- **Independent Variables:** prompt length, prompt condition, transcript, speaker, model.
- **Dependent Variables:** per-utterance and per-10 s-segment SIM, WER, $\rho_{\text{SIM}}$ and $\Delta_{\text{WER}}$ against ground truth, with paired bootstrap intervals over speakers.
- **Break & Falsify:** swap the SV model and show how far raw SIM moves; report whether rankings survive.
- **Alignment:** Lesson 10.2.
- **Effort Estimate:** 4.5h.

### LAB D — Consent and Watermark Robustness Audit

- **Hardware:** CPU (AudioSeal runs on CPU for short clips).
- **Objective:** embed AudioSeal watermarks in TTS output (resampled to 16 kHz), apply an edit suite, and calibrate a decision rule on watermarked and unwatermarked human speech; specify the consent record.
- **Pre-Registered Hypothesis:** default-threshold false positives on human speech are non-zero for at least one corpus slice (CLM-023); highpass filtering and white noise are the weakest edits, as in Table 3 (CLM-022).
- **Independent Variables:** `alpha`, edit type and strength, clip length, splice fraction, detection threshold, corpus slice.
- **Dependent Variables:** per-frame scores, $\hat p$, TPR/FPR with Wilson intervals, message bit accuracy, attribution accuracy at $N = 10, 100, 1000$ registered IDs, audible quality change.
- **Break & Falsify:** splice 2 s of watermarked speech into 10 s of human speech; resample 16 -> 24 -> 16 kHz; run a neural codec; report every case the clip-level rule misses.
- **Alignment:** Lesson 10.6.
- **Effort Estimate:** 4h.

**Runnable arithmetic check (CPU, synthetic; not a quality experiment):**
```python
import math

# Lesson 10.1: VALL-E grid
r, Q, V = 24000 / 320, 8, 1024
assert r == 75.0
T, Tp = int(10 * r), int(3 * r)
assert (T, Tp) == (750, 225)
assert r * Q * math.log2(V) == 6000
ar, nar = T + 1, Q - 1
assert (ar, nar, ar + nar, T * Q) == (751, 7, 758, 6000)
assert Tp + T == 975
assert math.isclose(751 * 0.012 + 7 * 0.030, 9.222)
for d, a, f, ctx in [(6, 451, 3600, 675), (20, 1501, 12000, 1725), (60, 4501, 36000, 4725)]:
    t = int(d * 75)
    assert (t + 1, t * 8, 225 + t) == (a, f, ctx)

# Lesson 10.2: normalisation against ground truth
assert round(0.580 / 0.754, 3) == 0.769 and round(5.9 - 2.2, 1) == 3.7
assert round(0.337 / 0.754, 3) == 0.447 and round(0.643 / 0.779, 3) == 0.825
assert round(0.61 / 0.72, 3) == 0.847 and round(3.0 - 1.9, 1) == 1.1
assert round(4.5 - 4.38, 2) == 0.12 and round(4.5 - 3.45, 2) == 1.05 and round(4.38 - 3.45, 2) == 0.93

# Lesson 10.3: RAS paper vs code, guards, null repeat probability
window = [512, 77, 77, 77, 300, 9, 77, 41, 41, 6]
def paper_fires(draw, K=10, tr=0.1):
    m = sum(c == draw for c in window[-K:])
    return (1 + m) / K > tr
def code_fires(draw, win=10, tau=0.1):
    return sum(c == draw for c in window[-win:]) >= win * tau
assert paper_fires(77) and code_fires(77)
assert not paper_fires(1000) and not code_fires(1000)
assert paper_fires(41, tr=0.15) and code_fires(41, tau=0.15)
assert paper_fires(300, tr=0.15) and not code_fires(300, tau=0.15)
assert math.isclose(0.3 / 0.4, 0.75)
for n, lo, hi, s0, s1 in [(40, 80, 800, 3.2, 32.0), (12, 24, 240, 0.96, 9.6), (150, 300, 3000, 12.0, 120.0)]:
    assert (int(n * 2), int(n * 20)) == (lo, hi)
    assert math.isclose(lo / 25, s0) and math.isclose(hi / 25, s1)
assert round(1 - (1 - 1 / 6561) ** 10, 4) == 0.0015
assert round(1 - (1 - 1 / 1024) ** 10, 4) == 0.0097

# Lesson 10.4: grouping and token rates
def n_ar(d, rate, g=1):
    return math.ceil(d * rate / g) + 1
assert [n_ar(10, 75, g) for g in (1, 2, 4, 8)] == [751, 376, 189, 95]
assert [n_ar(30, 75, g) for g in (1, 2, 4, 8)] == [2251, 1126, 564, 283]
assert n_ar(30, 25) == 751 and n_ar(10, 25) == 251
assert round(25 * math.log2(6561), 2) == 316.99
assert 50 * math.log2(4096) == 600
assert 87.5 / 6.25 == 14 and 2 ** 14 == 16384 and math.ceil(6.25 * 10) + 1 == 64
assert 24000 / 3200 == 7.5 and 10 * 7.5 == 75
assert round(0.643 - 0.566, 3) == 0.077 and round(4.2 - 1.5, 1) == 2.7

# Lesson 10.5: CosyVoice 2 chain and FSQ
assert 3 ** 8 == 9 ** 4 == 81 ** 2 == 6561
assert all((2 * k + 1) ** d == 6561 for k, d in [(1, 8), (4, 4), (40, 2)])
h = [2, 0, 0, 0, 0, 0, 0, 1]  # K_fsq = 1, D = 8 (S3Tokenizer shape), index j = 0 first
assert sum(v * 3 ** j for j, v in enumerate(h)) == 2189 and 3 ** 8 - 1 == 6560
assert round(math.log2(963), 2) == 9.91 and round(math.log2(6561), 2) == 12.68
assert (250 * 2, 24000 // 50, 500 * 480) == (500, 480, 240000)
assert 15 / 25 == 0.6 and 15 / 5 == 3 and math.ceil(250 / 15) == 17
assert (4 * 25, 100 * 2, 200 * 480, math.ceil(100 / 15)) == (100, 200, 96000, 7)

# Lesson 10.6: watermark fractions and chance matches
assert (2 * 16000) / (10 * 16000) == 0.2
assert math.isclose(3 * 1.5 / 30, 0.15)
assert 2 ** 16 == 65536 and round(1 / 65536, 7) == 0.0000153
assert round(1000 / 65536, 4) == 0.0153
```

## 07 Break / Incident Scenarios

### Incident 10.1 — Repeated Phrases After an Inference-Engine Migration

**Incident Symptoms:**
A voice product moves its CosyVoice-class LM from the reference PyTorch loop to an accelerated LLM engine to cut time to first audio. Latency improves. Within a day, support tickets report sentences read twice, a word stuttered in the first streamed packet, and occasional 20-30 s outputs for one-line answers. Round-trip WER on the nightly set is flat because the set has short, simple sentences. The decoding YAML is unchanged.

**Diagnostic Protocol (Task):**
1. **Form Competing Hypotheses:** RAS bypassed on the new path (CLM-012, **H** CLM-025); a different top-k/top-p default; length guards computed differently; prompt audio or transcript changed; checkpoint mismatch between LM and flow model; first-chunk streaming artifact independent of the engine; text front end change (numbers expanding); a real model regression from an unrelated update.
2. **Identify Missing Evidence:** per-request serving path, effective sampling parameters as executed (not as configured), seeds, `min_len`/`max_len` and whether each was hit, generated token ids, prompt hash and transcript, checkpoint hashes, ASR transcripts of affected outputs.
3. **Design Discriminating Measurements:** replay the same prompts, texts and seeds through both paths; count repeated n-grams, RAS trigger events (reference path only), `max_len` hits and duration ratios; then add RAS to the engine path (or route repetitive slices back) and replay. Add long and repetitive sentences to the nightly set.
4. **Rank Explanations:** the cause that reproduces the regression on matched replays and disappears when only that factor is reverted ranks first; weigh two upstream user reports (CLM-031), both closed by the stale bot with no maintainer reply, so neither is a confirmed diagnosis. #1877 reports CosyVoice 2 served on vLLM or Triton emitting long repeated tokens up to `max_tokens`, with the reporter noting RAS mitigates it on vLLM: consistent with the RAS-bypass hypothesis. #1902 reports Fun-CosyVoice3-0.5B with a 3 s prompt reading a sentence twice, serving path not stated: a reminder that repetition can also come from the model or prompt, so the reference path must be replayed too.
5. **Intervene:** restore repetition-aware resampling on every path (custom logits processor or route back), log effective decoding parameters per request, tighten `max_len` for short texts, and add a parity test that fails CI when two paths diverge in sampler behaviour.
6. **Remeasure:** repeated-n-gram and `max_len` hit rates with intervals on the expanded set, WER by slice, time to first audio, and a canary before full rollout.

### LAYER 3: MASTERY / ASSESSMENT LAYER

## 08 Mastery Assessment

### Enterprise Transfer Problem — Consented Cloned-Voice Narration at Scale

A company wants support articles (up to 5 minutes) read in the voices of consenting staff narrators, generated overnight in bulk and on demand for short snippets, in English and two other languages, with every output traceable to the generating model version.

**Required Deliverables:**
1. token-contract calculation for the chosen model: AR steps, context, bit rate for 10 s, 60 s and 5 min, with chunking assumptions;
2. decoding configuration (sampler, RAS constants, length guards) and a parity test across every serving path;
3. LAB B evidence: repetition, skipping and length-hit rates by sentence class, before and after guards;
4. LAB C evidence: prompt-capture specification (length, room, transcript) from measured SIM/WER curves, with ground-truth rows and intervals;
5. per-segment SIM for long-form output and a drift threshold;
6. tokenizer and architecture justification (semantic-token LM plus flow matching versus an alternative from §05), citing pinned constants;
7. consent record schema, revocation flow and audit log;
8. watermark plan: embedding point, sample-rate handling, calibrated threshold and FPR on human speech, attribution scheme, detector custody;
9. Incident 10.1-style diagnosis for one injected regression.

## 09 Required Evidence & Rubric

### Required Artifact: Codec-LM Voice Release Report

Submit the token calculator, decoding parity test, repetition/length tables, cloning curves with protocol tuple, per-segment SIM plots, pinned source trace notes, consent schema, watermark calibration results and the incident write-up.

### Rubric Dimensions

- **Mechanism:** *Insufficient* says "the model clones voices." *Competent* traces prompt -> AR -> NAR or LM -> flow -> vocoder. *Strong* locates each failure at a stage and a decoding decision.
- **Mathematics:** *Insufficient* quotes step counts. *Competent* derives passes, context, bit rate and RAS triggers. *Strong* reconciles paper and code conventions and predicts where they diverge.
- **Evaluation:** *Insufficient* reports one SIM. *Competent* fixes SV/ASR pipelines and ground-truth rows. *Strong* reports per-segment SIM, slices and paired intervals, and refuses cross-paper comparisons.
- **Implementation:** *Insufficient* runs a demo. *Competent* pins commits and configs. *Strong* proves sampler parity across serving paths.
- **Safety:** *Insufficient* ignores cloning risk. *Competent* adds consent and a watermark. *Strong* calibrates detection on human speech, tests edits, protects detector weights and binds consent to voice IDs.
- **Diagnosis:** *Insufficient* guesses. *Competent* replays with matched seeds. *Strong* isolates one factor at a time and remeasures.

## 10 Capability Traceability Matrix

| Capability | Taught | Practiced | Assessed | Evidence (artifact reviewers open) |
|---|---|---|---|---|
| Token-contract arithmetic | 10.1, 10.4 | 10.1 and 10.4 Guided Practice; LAB A | Mastery deliverable 1 | LAB A calculator output and fitted per-step cost |
| Zero-shot prompting and cloning evaluation | 10.2 | 10.2 Guided Practice; LAB C | Mastery deliverables 4-5 | LAB C curves with protocol tuple and ground-truth rows |
| Decoding stability and serving parity | 10.3 | 10.3 Guided Practice; LAB B | Mastery deliverables 2-3, 9; Incident 10.1 | LAB B repetition/length tables and parity test |
| Pinned source trace | 10.1, 10.3, 10.5, 10.6; §05 trace | LAB A/B/D source reading | Mastery deliverables 2, 6 | Notes on `VALLF.inference`, `ras_sampling`, `inference_wrapper`, `detect_watermark` at pinned commits |
| Semantic-token LM architecture | 10.5 | 10.5 Guided Practice; LAB A | Mastery deliverable 6 | Constant chain tokens -> mel -> samples; tokenizer comparison |
| Consent and watermarking | 10.6 | 10.6 Guided Practice; LAB D | Mastery deliverables 7-8 | LAB D calibration with FPR intervals, edit table, consent schema |

## 11 Exit Criteria & Module Wrap-Up

### Exit Criteria

A learner passes when they can derive AR/NAR passes, context and bit rate for any token contract; explain why codec LMs repeat, skip or run away and bound each failure; reproduce RAS from the paper and from code and state exactly where they differ; prove that every serving path applies the same decoding guards; evaluate cloning with a fixed metric protocol; explain the CosyVoice two-stage design with its constants; and defend a consent and watermark plan with measured false-positive rates.

### Module Wrap-Up (Final Mental Model Reconstruction)

A codec LM is a sampler walking a token grid. Count the steps from the token contract, constrain the walk with resampling and length guards, judge the result with fixed metric pipelines against ground truth, and never ship a cloned voice without recorded consent and a detectable, privately verified mark.

### Cost & Telemetry Hook

- [Lesson 22.1](../../advanced-ai-engineering/22-ai-economics/README.md): cost per second of accepted audio (passing WER, repetition and length gates), not per request.
- [Lesson 23.1](../../advanced-ai-engineering/23-observability-reliability/README.md) and [Lesson 23.4](../../advanced-ai-engineering/23-observability-reliability/README.md): emit serving path, effective sampler parameters, RAS trigger count, `min_len`/`max_len` hits, output duration ratio and watermark embed status per request; alert on repetition and length-hit rates.
- [Module 18](../../advanced-ai-engineering/18-ai-security/README.md): detector custody and consent records are security assets.

## 12 Competency Targets

```yaml
competency:
  sfia: 5
  bloom: Evaluate -> Create
  solo: Relational -> Extended Abstract
  dreyfus: Competent
```
